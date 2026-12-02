# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Absorbed-MLA sparse attention core for GLM-5.3 (Q/K width 576, V/O width 512).

Contract (single shared latent "KV head", no attention sink)::

    q   [N, H, 576]  bf16   absorbed nope(512) | rope(64)
    kv  [Nkv, 576]   bf16   kv_latent(512) | k_rope(64)
    idx [N, K]       int32  absolute rows of ``kv``; negative = masked
    out [N, H, 512]         softmax(scale * q.kv[idx]) @ kv[idx][..., :512]

Backends
--------
``triton``  Dedicated 576/512 Triton fwd + bwd (``sparse_mla_triton``, M2).
            No D padding, fp32 in-kernel delta, deterministic chunked dKV
            gather instead of the N*K*D intermediate.  Default.
``aiter``   AITER ``sparse_mla_dsv4_train`` (fwd + bwd), kept for A/B only.
            It pads D to 1024, needs a forced small tile config, and its
            backward materialises ``[N, K, 576]`` fp32.
``torch``   Chunked fp32 reference with autograd, for parity tests.
"""

from __future__ import annotations

import contextlib

import torch

D_LATENT = 512
D_QK = 576


@contextlib.contextmanager
def _large_d_kernel_config():
    """Force tile sizes that fit LDS for D=576 (padded to 1024) on gfx950."""
    import aiter.ops.triton.attention.sparse_mla_dsv4_train as m
    import triton

    cfg = triton.Config({"BLOCK_H": 16, "BLOCK_K": 16}, num_warps=4, num_stages=1)
    orig = m.get_tuned_kernel_config
    m.get_tuned_kernel_config = lambda *a, **k: cfg
    try:
        yield
    finally:
        m.get_tuned_kernel_config = orig


def _fwd_fp32_out(q, kv, idx, scale):
    """AITER fwd kernel launched with an fp32 ``out`` buffer.

    The shipped wrapper allocates ``out`` in ``q.dtype``; the backward then
    derives ``delta = sum(O * dO)`` from the bf16-rounded O, which biases dq
    (1.3e-2 vs 2.8e-3 relative error on real layer data).  The kernel stores its
    fp32 accumulator, so an fp32 buffer yields the unrounded O for free.
    Stopgap until the dedicated 576/512 kernel (M2) computes delta in-kernel.
    """
    import aiter.ops.triton.attention.sparse_mla_dsv4_train as m
    import triton

    n, h, d = q.shape
    topk = idx.shape[1]
    out = torch.empty(n, h, d, device=q.device, dtype=torch.float32)
    lse = torch.empty(n, h, device=q.device, dtype=torch.float32)
    sink = torch.empty(1, device=q.device, dtype=torch.float32)
    cfg = m.get_tuned_kernel_config(
        "attention", "SPARSE_MLA_DSV4_TRAIN", "_sparse_mla_fwd_kernel", m._FWD_FALLBACK
    )
    bh, bk = cfg.kwargs["BLOCK_H"], cfg.kwargs["BLOCK_K"]
    m._sparse_mla_fwd_kernel[(n, triton.cdiv(h, bh))](
        q,
        kv,
        idx,
        sink,
        out,
        lse,
        q.stride(0),
        q.stride(1),
        kv.stride(0),
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        idx.stride(0),
        h,
        d,
        kv.shape[0],
        topk,
        scale,
        HAS_ATTN_SINK=False,
        BLOCK_D=triton.next_power_of_2(d),
        BLOCK_H=bh,
        BLOCK_K=bk,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )
    return out, lse


class _SparseMLA576Triton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, idx, scale):
        with _large_d_kernel_config():
            out32, lse = _fwd_fp32_out(q, kv, idx, scale)
        # keep fp32 O for the backward delta; trailing 64 rope columns are unused
        ctx.save_for_backward(q, kv, out32[..., :D_LATENT].contiguous(), idx, lse)
        ctx.scale = scale
        return out32[..., :D_LATENT].to(q.dtype)

    @staticmethod
    def backward(ctx, do):
        import aiter.ops.triton.attention.sparse_mla_dsv4_train as m

        q, kv, o32, idx, lse = ctx.saved_tensors
        do_full = torch.zeros(*q.shape[:2], D_QK, device=q.device, dtype=do.dtype)
        do_full[..., :D_LATENT] = do
        o_full = torch.zeros(*q.shape[:2], D_QK, device=q.device, dtype=torch.float32)
        o_full[..., :D_LATENT] = o32
        with _large_d_kernel_config():
            dq, dkv, _ = m.sparse_mla_bwd(
                q, kv, o_full, do_full, idx, lse, None, ctx.scale
            )
        return dq.to(q.dtype), dkv.to(kv.dtype), None, None


def _torch_chunk(q, kv, idx, scale):
    valid = idx >= 0
    sel = kv[idx.clamp(min=0).long()]  # [c, K, 576]
    s = torch.einsum("chd,ckd->chk", q.float(), sel.float()) * scale
    s = s.masked_fill(~valid[:, None, :], float("-inf"))
    p = torch.softmax(s, dim=-1)
    o = torch.einsum("chk,ckd->chd", p, sel[..., :D_LATENT].float())
    return o.to(q.dtype)


def _sparse_mla_torch(q, kv, idx, scale, chunk: int = 128):
    from torch.utils.checkpoint import checkpoint

    outs = []
    for s0 in range(0, q.shape[0], chunk):
        sl = slice(s0, s0 + chunk)
        outs.append(
            checkpoint(_torch_chunk, q[sl], kv, idx[sl], scale, use_reentrant=False)
        )
    return torch.cat(outs, dim=0)


def sparse_mla_576_512(q, kv, idx, scale: float, backend: str = "triton"):
    assert q.shape[-1] == D_QK and kv.shape[-1] == D_QK, (q.shape, kv.shape)
    if backend == "triton":
        from atomrl.lumen.kernels.glm53.sparse_mla_triton import (
            sparse_mla_576_512_triton,
        )

        return sparse_mla_576_512_triton(q.contiguous(), kv.contiguous(), idx, scale)
    idx = idx.to(torch.int32).contiguous()
    if backend == "aiter":
        return _SparseMLA576Triton.apply(q.contiguous(), kv.contiguous(), idx, scale)
    if backend == "torch":
        return _sparse_mla_torch(q, kv, idx, scale)
    raise ValueError(f"unknown GLM-5.3 sparse MLA backend: {backend!r}")
