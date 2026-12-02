# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GPU unit tests for the dedicated GLM-5.3 576/512 sparse MLA Triton kernels (M2).

Run inside the ROCm container (needs a visible GPU); skipped on CPU-only hosts.
"""

from __future__ import annotations

import importlib

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():  # pragma: no cover - host without GPU
    pytest.skip("needs a GPU", allow_module_level=True)

M = importlib.import_module("atomrl.lumen.kernels.glm53.sparse_mla_triton")
SCALE = 1.0 / 16.0
H = 64


def _make(n, k, nkv=None, seed=0, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    nkv = nkv or n
    kv = torch.randn(nkv, 576, device=device, generator=g)
    q = torch.randn(n, H, 576, device=device, generator=g) * 0.5
    do = torch.randn(n, H, 512, device=device, generator=g)
    rows = []
    for i in range(n):
        vis = min(i + 1, k, nkv)
        sel = torch.randperm(min(i + 1, nkv), device=device, generator=g)[:vis]
        pad = torch.full((k - vis,), -1, device=device, dtype=sel.dtype)
        rows.append(torch.cat([sel, pad]))
    idx = torch.stack(rows).int()
    return q, kv, do, idx


def _ref(q, kv, idx, do):
    """fp32 eager reference with autograd. Fully-masked rows give o = 0, grads 0."""
    qq = q.float().detach().requires_grad_()
    kk = kv.float().detach().requires_grad_()
    valid = (idx >= 0) & (idx < kk.shape[0])
    sel = kk[torch.where(valid, idx, torch.zeros_like(idx)).long()]
    s = torch.einsum("nhd,nkd->nhk", qq, sel) * SCALE
    s = s.masked_fill(~valid[:, None, :], float("-inf"))
    p = torch.softmax(s, dim=-1).nan_to_num(0.0)
    o = torch.einsum("nhk,nkd->nhd", p, sel[..., :512])
    o.backward(do.float())
    return o.detach(), qq.grad, kk.grad


def _run(q, kv, idx, do, dtype):
    qq = q.to(dtype).detach().requires_grad_()
    kk = kv.to(dtype).detach().requires_grad_()
    o = M.sparse_mla_576_512_triton(qq, kk, idx, SCALE)
    o.backward(do.to(dtype))
    return o.detach().float(), qq.grad.float(), kk.grad.float()


def _rel(a, b):
    return ((a - b).norm() / b.norm().clamp(min=1e-12)).item()


@pytest.mark.parametrize("n,k", [(192, 96), (300, 257)])
def test_fp32_matches_reference_exactly(n, k):
    q, kv, do, idx = _make(n, k)
    ro, rq, rk = _ref(q, kv, idx, do)
    o, dq, dkv = _run(q, kv, idx, do, torch.float32)
    assert _rel(o, ro) < 1e-5
    assert _rel(dq, rq) < 1e-5
    assert _rel(dkv, rk) < 1e-5


def test_bf16_within_bf16_rounding():
    q, kv, do, idx = _make(256, 128)
    ro, rq, rk = _ref(q, kv, idx, do)
    o, dq, dkv = _run(q, kv, idx, do, torch.bfloat16)
    # output rounding to bf16 dominates; delta from fp32 O keeps dq at that level
    assert _rel(o, ro) < 1e-2
    assert _rel(dq, rq) < 1e-2
    assert _rel(dkv, rk) < 1e-2


def test_fully_masked_rows_and_duplicates():
    n, k, nkv = 64, 32, 40
    q, kv, do, idx = _make(n, k, nkv=nkv, seed=3)
    idx[5] = -1  # a token that sees nothing
    idx[7, 1:] = idx[7, 0]  # repeated kv row inside one token
    ro, rq, rk = _ref(q, kv, idx, do)
    o, dq, dkv = _run(q, kv, idx, do, torch.float32)
    assert torch.equal(o[5], torch.zeros_like(o[5]))
    assert torch.equal(dq[5], torch.zeros_like(dq[5]))
    assert _rel(o, ro) < 1e-5
    assert _rel(dq, rq) < 1e-5
    assert _rel(dkv, rk) < 1e-5


def test_out_of_range_index_is_masked():
    n, k, nkv = 32, 16, 20
    q, kv, do, idx = _make(n, k, nkv=nkv, seed=4)
    idx[3, 0] = nkv + 100  # >= Nkv must be treated like -1, not read out of bounds
    idx[3, 1] = -7
    ro, _rq, rk = _ref(q, kv, idx, do)
    o, _dq, dkv = _run(q, kv, idx, do, torch.float32)
    assert _rel(o, ro) < 1e-5 and _rel(dkv, rk) < 1e-5


def test_backward_is_bitwise_deterministic():
    q, kv, do, idx = _make(512, 256, seed=5)
    a = _run(q, kv, idx, do, torch.bfloat16)
    b = _run(q, kv, idx, do, torch.bfloat16)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_chunking_does_not_change_result(monkeypatch):
    q, kv, do, idx = _make(400, 128, seed=6)
    full = _run(q, kv, idx, do, torch.float32)
    # force ~37-token chunks so the gather runs for many chunks
    monkeypatch.setattr(M, "BUF_BYTES", 37 * 128 * 576 * 4)
    assert M._chunk_tokens(128) == 37
    chunked = _run(q, kv, idx, do, torch.float32)
    for x, y in zip(full, chunked):
        assert _rel(y, x) < 1e-6


def test_fwd_saves_fp32_output_and_finite_lse():
    q, kv, _do, idx = _make(128, 64, seed=7)
    idx[0] = -1
    o32, lse = M.sparse_mla_fwd(q, kv, idx, SCALE)
    assert o32.dtype == torch.float32 and o32.shape == (128, H, 512)
    assert torch.isneginf(lse[0]).all()
    assert torch.isfinite(lse[1:]).all()


def test_backward_rejects_head_blocks_smaller_than_heads():
    q, kv, do, idx = _make(64, 32, seed=8)
    o32, lse = M.sparse_mla_fwd(q, kv, idx, SCALE)
    bad = dict(
        M.BWD_CONFIG, BLOCK_H=32
    )  # H=64: two head blocks would race on dK buffer
    with pytest.raises(ValueError, match="BLOCK_H >= H"):
        M.sparse_mla_bwd(q, kv, do, o32, idx, lse, SCALE, bad)
    # a covering block size and a different K tile must agree with the default
    ok = dict(M.BWD_CONFIG, BLOCK_H=64, BLOCK_K=32)
    d_def = M.sparse_mla_bwd(q, kv, do, o32, idx, lse, SCALE)
    d_alt = M.sparse_mla_bwd(q, kv, do, o32, idx, lse, SCALE, ok)
    for x, y in zip(d_def, d_alt):
        assert _rel(y, x) < 1e-6
