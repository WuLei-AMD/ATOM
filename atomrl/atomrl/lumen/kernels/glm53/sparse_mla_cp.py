# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Context-parallel sparse MLA 576/512 for GLM-5.3.

Every CP rank owns ``s_local`` query tokens (layout: see ``ops.glm53.cp``) and the
matching ``s_local`` rows of the shared latent KV.  The sparse core needs the whole
KV, so::

    forward   kv_nat = natural_order(all_gather(kv_local))          [b*S, 576]
    backward  dkv_nat (fp32, from the kernel)  -> rank-major order
              -> reduce_scatter(sum) in fp32 -> dkv_local

Gather and reduce-scatter live inside one ``autograd.Function`` on purpose: the
kernel produces an fp32 ``dkv`` and the CP partial sums must be added in fp32.
If the gather were a separate op, autograd would cast ``dkv`` to bf16 at the
kernel boundary and the reduce-scatter would add four bf16-rounded partials.

``idx`` holds *natural global* positions ``[b, s_local, K]`` (negative = masked);
per-sample offsets into the flattened ``[b * S]`` KV are applied here.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from atomrl.lumen.kernels.glm53 import sparse_mla_triton as M
from atomrl.lumen.ops.glm53.cp import cp_all_positions, cp_natural_index


def _flat_idx(idx: torch.Tensor, seq_global: int) -> torch.Tensor:
    """``[b, s_local, K]`` natural positions -> ``[b*s_local, K]`` rows of ``[b*S]``."""
    b, s_local, k = idx.shape
    if b > 1:
        off = (torch.arange(b, device=idx.device, dtype=torch.int32) * seq_global).view(
            b, 1, 1
        )
        idx = torch.where(idx >= 0, idx + off, idx)
    return idx.reshape(b * s_local, k).contiguous()


def _gather_kv_natural(kv_local: torch.Tensor, group, layout: str) -> torch.Tensor:
    """``[b, s_local, 576]`` -> natural-order ``[b*S, 576]`` (no autograd)."""
    b, s_local, d = kv_local.shape
    cp = group.size()
    parts = [torch.empty_like(kv_local) for _ in range(cp)]
    dist.all_gather(parts, kv_local.contiguous(), group=group)
    rank_major = torch.cat(parts, dim=1)  # [b, cp*s_local, d]
    inv = cp_natural_index(s_local, cp, layout, kv_local.device)
    return rank_major.index_select(1, inv).reshape(b * cp * s_local, d).contiguous()


class _SparseMLA576CP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv_local, idx, scale, group, layout):
        b, s_local, _ = kv_local.shape
        cp = group.size()
        idx_flat = _flat_idx(idx.to(torch.int32), cp * s_local)
        kv_nat = _gather_kv_natural(kv_local, group, layout)
        o32, lse = M.sparse_mla_fwd(q, kv_nat, idx_flat, scale)
        ctx.save_for_backward(q, kv_nat, o32, idx_flat, lse)
        ctx.scale, ctx.group, ctx.layout = scale, group, layout
        ctx.shape = (b, s_local)
        ctx.kv_dtype = kv_local.dtype
        return o32.to(q.dtype)

    @staticmethod
    def backward(ctx, do):
        q, kv_nat, o32, idx_flat, lse = ctx.saved_tensors
        b, s_local = ctx.shape
        group, layout = ctx.group, ctx.layout
        cp = group.size()
        dq, dkv = M.sparse_mla_bwd(q, kv_nat, do, o32, idx_flat, lse, ctx.scale)
        # natural [b, S, d] fp32 -> rank-major [cp, b, s_local, d] -> reduce-scatter(sum)
        d = dkv.shape[-1]
        pos = cp_all_positions(s_local, cp, layout, dkv.device)
        rank_major = dkv.view(b, cp * s_local, d).index_select(1, pos)
        send = (
            rank_major.view(b, cp, s_local, d)
            .permute(1, 0, 2, 3)
            .reshape(cp * b, s_local, d)
        )
        out = torch.empty(b, s_local, d, device=dkv.device, dtype=torch.float32)
        dist.reduce_scatter_tensor(out, send.contiguous(), group=group)
        return dq.to(q.dtype), out.to(ctx.kv_dtype), None, None, None, None


def _sparse_mla_cp_torch(q, kv_local, idx, scale, group, layout):
    """Differentiable fp32 reference path (``backend='torch'``): autograd all-gather."""
    from torch.distributed.nn.functional import all_gather

    from atomrl.lumen.kernels.glm53.sparse_mla import _sparse_mla_torch

    b, s_local, d = kv_local.shape
    cp = group.size()
    parts = all_gather(kv_local.contiguous(), group=group)
    rank_major = torch.cat(parts, dim=1)
    inv = cp_natural_index(s_local, cp, layout, kv_local.device)
    kv_nat = rank_major.index_select(1, inv).reshape(b * cp * s_local, d)
    idx_flat = _flat_idx(idx.to(torch.int32), cp * s_local)
    return _sparse_mla_torch(q, kv_nat, idx_flat, scale)


def sparse_mla_576_512_cp(
    q: torch.Tensor,
    kv_local: torch.Tensor,
    idx: torch.Tensor,
    scale: float,
    group,
    layout: str = "zigzag",
    backend: str = "triton",
) -> torch.Tensor:
    """Sparse MLA over the full (CP-gathered) KV for this rank's queries.

    q ``[b*s_local, H, 576]`` (batch-major), kv_local ``[b, s_local, 576]``,
    idx ``[b, s_local, K]`` natural global positions.  Returns ``[b*s_local, H, 512]``.
    """
    assert kv_local.dim() == 3 and q.shape[0] == kv_local.shape[0] * kv_local.shape[1]
    if backend == "triton":
        return _SparseMLA576CP.apply(
            q.contiguous(), kv_local.contiguous(), idx, scale, group, layout
        )
    if backend == "torch":
        return _sparse_mla_cp_torch(q, kv_local, idx, scale, group, layout)
    raise ValueError(f"unsupported CP sparse MLA backend: {backend!r}")
