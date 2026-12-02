# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Dedicated Triton sparse MLA kernels for GLM-5.3 (Q/K 576 = 512 nope + 64 rope, V 512).

Contract (single shared latent KV head, no attention sink)::

    q   [N, H, 576]  absorbed nope(512) | rope(64)
    kv  [Nkv, 576]   kv_latent(512) | k_rope(64)
    idx [N, K]       int32 absolute kv rows, negative / >= Nkv = masked
    o   [N, H, 512]  softmax(scale * q.kv[idx]) @ kv[idx][..., :512]

Design (M2):

* Q/K 576 is split into 512 + 64 and each part is its own ``tl.dot``; there is
  no power-of-two padding to 1024 (the AITER kernel spends ~45% of its MMA and
  LDS on the padding).
* Forward keeps O in fp32 and saves it.  The backward computes
  ``delta = sum(O * dO)`` *inside* the kernel from that fp32 O.  Using the
  bf16-rounded output for delta biases dq.
* Backward is token-major: one CTA per (token, head block) computes dQ in
  registers and writes its per-pair dK contribution ``[K, 576]`` to a bounded
  fp32 chunk buffer (plain stores, no atomics).  A global CSR over the valid
  (kv row, pair) entries then gathers each kv row's contributions in a fixed
  order.  The result is deterministic, and the buffer is ``chunk * K * 576 * 4``
  bytes instead of the AITER ``N * K * D`` intermediate.
* ``IEEE`` (fp32 inputs) uses ``input_precision="ieee"`` for exact fp32 dots.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

D_NOPE = 512
D_ROPE = 64
D_QK = D_NOPE + D_ROPE

# Tile config: BLOCK_H covers all local heads (pow2, >= 16), BLOCK_K=16, 4 warps.
# Measured on gfx950 with ``tests/perf/bench_glm53_sparse_mla.py --sweep``: BK=16
# beats 32/64 (larger K tiles spill registers) and nw=4 beats 8 at both H=64
# (TP1) and H=32 (TP2, real CP4 recipe shape).  A BLOCK_H wider than H wastes MMA
# rows (H=32 with BLOCK_H=64: fwd 23.0 ms vs 11.6 ms).  The backward *requires*
# BLOCK_H >= H: the dK chunk buffer has one row per (token, k), so two head-block
# CTAs of the same token would overwrite each other's partial sums.
FWD_CONFIG = {"BLOCK_K": 16, "num_warps": 4, "num_stages": 1}
BWD_CONFIG = {"BLOCK_K": 16, "num_warps": 4, "num_stages": 1}


def _config(base: dict, heads: int) -> dict:
    cfg = dict(base)
    cfg.setdefault("BLOCK_H", max(16, triton.next_power_of_2(heads)))
    return cfg


GATHER_BLOCK = 32
# bound on the dK chunk buffer; chunk tokens = BUF_BYTES // (K * 576 * 4)
BUF_BYTES = 1 << 30
# dtype of the per-pair dK buffer: fp32 is exact; bf16 halves the dK traffic
DK_BUF_DTYPE = torch.float32


@triton.jit
def _dot(a, b, IEEE: tl.constexpr):
    if IEEE:
        return tl.dot(a, b, input_precision="ieee")
    else:
        return tl.dot(a, b)


@triton.jit
def _sparse_mla_fwd_kernel(
    q_ptr,
    kv_ptr,
    idx_ptr,
    o_ptr,
    lse_ptr,
    stride_qn,
    stride_qh,
    stride_kvn,
    stride_on,
    stride_oh,
    stride_lsen,
    stride_idxn,
    H,
    Nkv,
    K,
    scale,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IEEE: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    hm = h < H
    dn = tl.arange(0, D_NOPE)
    dr = tl.arange(0, D_ROPE)
    ko = tl.arange(0, BLOCK_K)

    q_base = q_ptr + tok * stride_qn + h[:, None] * stride_qh
    qn = tl.load(q_base + dn[None, :], mask=hm[:, None], other=0.0)
    qr = tl.load(q_base + D_NOPE + dr[None, :], mask=hm[:, None], other=0.0)

    m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, D_NOPE), dtype=tl.float32)

    for k0 in tl.range(0, K, BLOCK_K):
        kp = k0 + ko
        kin = kp < K
        slot = tl.load(idx_ptr + tok * stride_idxn + kp, mask=kin, other=-1).to(
            tl.int64
        )
        valid = kin & (slot >= 0) & (slot < Nkv)
        kv_base = kv_ptr + slot[:, None] * stride_kvn
        kn = tl.load(kv_base + dn[None, :], mask=valid[:, None], other=0.0)
        kr = tl.load(kv_base + D_NOPE + dr[None, :], mask=valid[:, None], other=0.0)

        ok = hm[:, None] & valid[None, :]
        s = (_dot(qn, tl.trans(kn), IEEE) + _dot(qr, tl.trans(kr), IEEE)) * scale
        s = tl.where(ok, s, float("-inf"))

        m_b = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_b)
        alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp(m_i - m_new))
        p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp(s - m_new[:, None]))
        p = tl.where(ok, p, 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + _dot(p.to(kn.dtype), kn, IEEE)
        m_i = m_new

    denom = tl.maximum(l_i, 1e-30)
    o = tl.where(l_i[:, None] > 0.0, acc / denom[:, None], 0.0)
    lse = tl.where(l_i > 0.0, tl.log(l_i) + m_i, float("-inf"))

    o_base = o_ptr + tok * stride_on + h[:, None] * stride_oh
    tl.store(o_base + dn[None, :], o, mask=hm[:, None])
    tl.store(lse_ptr + tok * stride_lsen + h, lse, mask=hm)


@triton.jit
def _sparse_mla_bwd_kernel(
    q_ptr,
    kv_ptr,
    do_ptr,
    o_ptr,
    idx_ptr,
    lse_ptr,
    dq_ptr,
    buf_ptr,
    stride_qn,
    stride_qh,
    stride_kvn,
    stride_don,
    stride_doh,
    stride_on,
    stride_oh,
    stride_idxn,
    stride_lsen,
    stride_dqn,
    stride_dqh,
    H,
    Nkv,
    K,
    scale,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IEEE: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    hm = h < H
    dn = tl.arange(0, D_NOPE)
    dr = tl.arange(0, D_ROPE)
    ko = tl.arange(0, BLOCK_K)

    q_base = q_ptr + tok * stride_qn + h[:, None] * stride_qh
    qn = tl.load(q_base + dn[None, :], mask=hm[:, None], other=0.0)
    qr = tl.load(q_base + D_NOPE + dr[None, :], mask=hm[:, None], other=0.0)
    dO = tl.load(
        do_ptr + tok * stride_don + h[:, None] * stride_doh + dn[None, :],
        mask=hm[:, None],
        other=0.0,
    )
    o32 = tl.load(
        o_ptr + tok * stride_on + h[:, None] * stride_oh + dn[None, :],
        mask=hm[:, None],
        other=0.0,
    )
    # fp32 delta, computed in-kernel from the fp32 forward output.
    delta = tl.sum(o32 * dO.to(tl.float32), axis=1)
    log2e = 1.4426950408889634
    lse2 = tl.load(lse_ptr + tok * stride_lsen + h, mask=hm, other=0.0) * log2e
    sl = scale * log2e

    acc_qn = tl.zeros((BLOCK_H, D_NOPE), dtype=tl.float32)
    acc_qr = tl.zeros((BLOCK_H, D_ROPE), dtype=tl.float32)

    for k0 in tl.range(0, K, BLOCK_K):
        kp = k0 + ko
        kin = kp < K
        slot = tl.load(idx_ptr + tok * stride_idxn + kp, mask=kin, other=-1).to(
            tl.int64
        )
        valid = kin & (slot >= 0) & (slot < Nkv)
        kv_base = kv_ptr + slot[:, None] * stride_kvn
        kn = tl.load(kv_base + dn[None, :], mask=valid[:, None], other=0.0)
        kr = tl.load(kv_base + D_NOPE + dr[None, :], mask=valid[:, None], other=0.0)

        ok = hm[:, None] & valid[None, :]
        s_raw = _dot(qn, tl.trans(kn), IEEE) + _dot(qr, tl.trans(kr), IEEE)
        p = tl.where(ok, tl.exp2(s_raw * sl - lse2[:, None]), 0.0)
        dpr = _dot(dO, tl.trans(kn), IEEE)
        dp = tl.where(ok, p * (dpr - delta[:, None]) * scale, 0.0)

        p_c = p.to(kn.dtype)
        dp_c = dp.to(kn.dtype)
        acc_qn += _dot(dp_c, kn, IEEE)
        acc_qr += _dot(dp_c, kr, IEEE)

        # dK_k = sum_h dp[h,k] q[h] + sum_h p[h,k] dO[h]  (value path is nope only)
        dk_n = _dot(tl.trans(dp_c), qn, IEEE) + _dot(tl.trans(p_c), dO, IEEE)
        dk_r = _dot(tl.trans(dp_c), qr, IEEE)
        # one row per (token, k) pair in the chunk buffer; invalid rows never read
        row = (tok * K + kp).to(tl.int64)
        buf_base = buf_ptr + row[:, None] * (D_NOPE + D_ROPE)
        tl.store(buf_base + dn[None, :], dk_n, mask=valid[:, None])
        tl.store(buf_base + D_NOPE + dr[None, :], dk_r, mask=valid[:, None])

    dq_base = dq_ptr + tok * stride_dqn + h[:, None] * stride_dqh
    tl.store(dq_base + dn[None, :], acc_qn, mask=hm[:, None])
    tl.store(dq_base + D_NOPE + dr[None, :], acc_qr, mask=hm[:, None])


@triton.jit
def _dkv_gather_kernel(
    buf_ptr,
    pos_ptr,
    lo_ptr,
    hi_ptr,
    dkv_ptr,
    base,
    stride_dkvn,
    D_QK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BG: tl.constexpr,
):
    """dkv[j] += sum of buf rows whose (global) pair position lies in [lo[j], hi[j])."""
    j = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    dm = d < D_QK
    start = tl.load(lo_ptr + j)
    end = tl.load(hi_ptr + j)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    gi_base = tl.arange(0, BG)
    for g0 in tl.range(start, end, BG):
        gi = g0 + gi_base
        gm = gi < end
        p = tl.load(pos_ptr + gi, mask=gm, other=0).to(tl.int64) - base
        rows = tl.load(
            buf_ptr + p[:, None] * D_QK + d[None, :],
            mask=gm[:, None] & dm[None, :],
            other=0.0,
        )
        acc += tl.sum(rows.to(tl.float32), axis=0)
    old = tl.load(dkv_ptr + j * stride_dkvn + d, mask=dm, other=0.0)
    tl.store(dkv_ptr + j * stride_dkvn + d, old + acc, mask=dm)


def _check(q, kv, idx):
    assert q.dim() == 3 and q.shape[-1] == D_QK, q.shape
    assert kv.dim() == 2 and kv.shape[-1] == D_QK, kv.shape
    assert idx.dim() == 2 and idx.shape[0] == q.shape[0], (idx.shape, q.shape)
    assert q.dtype == kv.dtype and q.dtype in (torch.bfloat16, torch.float32)
    assert q.is_contiguous() and kv.is_contiguous() and idx.is_contiguous()


def sparse_mla_fwd(q, kv, idx, scale: float, cfg=None):
    """Returns (o fp32 [N,H,512], lse fp32 [N,H])."""
    _check(q, kv, idx)
    n, h, _ = q.shape
    cfg = cfg or _config(FWD_CONFIG, h)
    o = torch.empty(n, h, D_NOPE, device=q.device, dtype=torch.float32)
    lse = torch.empty(n, h, device=q.device, dtype=torch.float32)
    grid = (n, triton.cdiv(h, cfg["BLOCK_H"]))
    _sparse_mla_fwd_kernel[grid](
        q,
        kv,
        idx,
        o,
        lse,
        q.stride(0),
        q.stride(1),
        kv.stride(0),
        o.stride(0),
        o.stride(1),
        lse.stride(0),
        idx.stride(0),
        h,
        kv.shape[0],
        idx.shape[1],
        scale,
        D_NOPE=D_NOPE,
        D_ROPE=D_ROPE,
        BLOCK_H=cfg["BLOCK_H"],
        BLOCK_K=cfg["BLOCK_K"],
        IEEE=q.dtype == torch.float32,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return o, lse


def _build_pair_csr(idx, nkv):
    """Sorted keys ``kv_row * NK + pos`` for all valid (kv row, pair) entries.

    ``pos = token * K + k`` is the global pair position.  Because keys are sorted,
    the entries of kv row j inside any token range [t0, t1) are a contiguous slice
    found by searchsorted, and they come out in ascending pos order (deterministic).
    """
    n, k = idx.shape
    nk = n * k
    flat = idx.reshape(-1).to(torch.int64)
    valid = (flat >= 0) & (flat < nkv)
    pos = torch.arange(nk, device=idx.device, dtype=torch.int64)[valid]
    keys = torch.sort(flat[valid] * nk + pos).values
    return keys, nk


def _chunk_tokens(k: int, dtype=torch.float32) -> int:
    return max(1, BUF_BYTES // (k * D_QK * torch.empty((), dtype=dtype).element_size()))


def sparse_mla_bwd(
    q, kv, do, o32, idx, lse, scale: float, cfg=None, chunk=None, dk_dtype=None
):
    """Returns (dq fp32 [N,H,576], dkv fp32 [Nkv,576]).  Deterministic."""
    _check(q, kv, idx)
    n, h, _ = q.shape
    cfg = cfg or _config(BWD_CONFIG, h)
    nkv = kv.shape[0]
    k = idx.shape[1]
    if cfg["BLOCK_H"] < h:
        raise ValueError(
            f"sparse MLA backward needs BLOCK_H >= H (got {cfg['BLOCK_H']} < {h}): "
            "the dK buffer is per (token, k), so head blocks would overwrite each other"
        )
    do = do.to(q.dtype).contiguous()
    dq = torch.empty(n, h, D_QK, device=q.device, dtype=torch.float32)
    dkv = torch.zeros(nkv, D_QK, device=q.device, dtype=torch.float32)
    if n == 0 or k == 0:
        return dq.zero_(), dkv

    keys, nk = _build_pair_csr(idx, nkv)
    inv_pos = keys % nk  # global pair position per entry, kv-row-major
    row_of = torch.arange(nkv, device=q.device, dtype=torch.int64) * nk

    dk_dtype = dk_dtype or DK_BUF_DTYPE
    ct = chunk or min(n, _chunk_tokens(k, dk_dtype))
    buf = torch.empty(ct * k, D_QK, device=q.device, dtype=dk_dtype)
    grid_h = triton.cdiv(h, cfg["BLOCK_H"])
    for t0 in range(0, n, ct):
        t1 = min(n, t0 + ct)
        m = t1 - t0
        _sparse_mla_bwd_kernel[(m, grid_h)](
            q[t0:t1],
            kv,
            do[t0:t1],
            o32[t0:t1],
            idx[t0:t1],
            lse[t0:t1],
            dq[t0:t1],
            buf,
            q.stride(0),
            q.stride(1),
            kv.stride(0),
            do.stride(0),
            do.stride(1),
            o32.stride(0),
            o32.stride(1),
            idx.stride(0),
            lse.stride(0),
            dq.stride(0),
            dq.stride(1),
            h,
            nkv,
            k,
            scale,
            D_NOPE=D_NOPE,
            D_ROPE=D_ROPE,
            BLOCK_H=cfg["BLOCK_H"],
            BLOCK_K=cfg["BLOCK_K"],
            IEEE=q.dtype == torch.float32,
            num_warps=cfg["num_warps"],
            num_stages=cfg["num_stages"],
        )
        lo = torch.searchsorted(keys, row_of + t0 * k)
        hi = torch.searchsorted(keys, row_of + t1 * k)
        _dkv_gather_kernel[(nkv,)](
            buf,
            inv_pos,
            lo,
            hi,
            dkv,
            t0 * k,
            dkv.stride(0),
            D_QK=D_QK,
            BLOCK_D=1024,
            BG=GATHER_BLOCK,
            num_warps=4,
        )
    return dq, dkv


class SparseMLA576Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, idx, scale):
        o32, lse = sparse_mla_fwd(q, kv, idx, scale)
        ctx.save_for_backward(q, kv, o32, idx, lse)
        ctx.scale = scale
        return o32.to(q.dtype)

    @staticmethod
    def backward(ctx, do):
        q, kv, o32, idx, lse = ctx.saved_tensors
        dq, dkv = sparse_mla_bwd(q, kv, do, o32, idx, lse, ctx.scale)
        return dq.to(q.dtype), dkv.to(kv.dtype), None, None


def sparse_mla_576_512_triton(q, kv, idx, scale: float):
    return SparseMLA576Function.apply(q, kv, idx.to(torch.int32).contiguous(), scale)
