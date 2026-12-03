# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSA indexer top-k: torch reference vs the AITER-style window/fold contract.

CPU tests check that the fused backend's contract (key-row windows, folded
softmax scale, -1 padding, ties to the smaller index) describes the same
selection as the torch path, including CP-style zigzag query positions.
The GPU test compares the real ``mqa_topk_bf16`` kernel when it is installed.
"""

from __future__ import annotations

import importlib.util

import pytest

torch = pytest.importorskip("torch")

from atomrl.lumen.ops.glm53 import dsa_topk as dt
from atomrl.lumen.ops.glm53.cp import cp_local_positions

HAS_AITER = importlib.util.find_spec("aiter") is not None


def _rand_inputs(s, h, d, t, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(s, h, d, generator=g)
    k = torch.randn(t, d, generator=g)
    w = torch.randn(s, h, generator=g).abs()
    return q, k, w


def _row_sets(x):
    return [set(r) for r in x.tolist()]


def test_validate_backend():
    assert dt.validate_backend("torch") == "torch"
    assert dt.validate_backend("aiter") == "aiter"
    with pytest.raises(ValueError):
        dt.validate_backend("cuda")


def test_causal_windows_clamp_to_key_count():
    pos = torch.tensor([0, 3, 100])
    starts, ends = dt.causal_windows(pos, 50)
    assert starts.dtype == torch.int32 and ends.dtype == torch.int32
    assert starts.tolist() == [0, 0, 0]
    assert ends.tolist() == [1, 4, 50]


def test_fold_scale_is_exact_for_relu_scores():
    torch.manual_seed(1)
    d = 16
    q, k, w = _rand_inputs(6, 4, d, 6)
    scale = d**-0.5
    direct = torch.einsum(
        "sh,sht->st", w, torch.relu(torch.einsum("shd,td->sht", q, k) * scale)
    )
    folded = torch.einsum(
        "sh,sht->st",
        dt.fold_softmax_scale(w, d),
        torch.relu(torch.einsum("shd,td->sht", q, k)),
    )
    torch.testing.assert_close(direct, folded)


def test_reference_matches_torch_path_causal():
    d, topk = 16, 5
    s = 40
    q, k, w = _rand_inputs(s, 8, d, s, seed=2)
    pos = torch.arange(s)
    got = dt.indexer_topk(q, k, w, topk, pos, pos, d**-0.5)
    starts, ends = dt.causal_windows(pos, s)
    ref = dt.reference_mqa_topk(q, k, dt.fold_softmax_scale(w, d), starts, ends, topk)
    assert got.shape == ref.shape == (s, topk)
    assert _row_sets(got) == _row_sets(ref)


def test_reference_matches_torch_path_zigzag_cp():
    # CP4 zigzag: each rank holds local queries at global positions; keys are full natural order
    d, topk, cp, s_local = 16, 6, 4, 8
    t = cp * s_local
    _, k, _ = _rand_inputs(1, 8, d, t, seed=3)
    k_pos = torch.arange(t)
    for rank in range(cp):
        pos = cp_local_positions(s_local, cp, rank, "zigzag", torch.device("cpu"))
        q, _, w = _rand_inputs(s_local, 8, d, t, seed=10 + rank)
        got = dt.indexer_topk(q, k, w, topk, pos, k_pos, d**-0.5)
        starts, ends = dt.causal_windows(pos, t)
        ref = dt.reference_mqa_topk(
            q, k, dt.fold_softmax_scale(w, d), starts, ends, topk
        )
        assert _row_sets(got) == _row_sets(ref), f"rank {rank}"


def test_reference_output_layout_padding_and_order():
    d, topk = 8, 4
    q, k, w = _rand_inputs(5, 2, d, 5, seed=4)
    pos = torch.arange(5)
    starts, ends = dt.causal_windows(pos, 5)
    out = dt.reference_mqa_topk(q, k, dt.fold_softmax_scale(w, d), starts, ends, topk)
    # row 0 sees one key: index 0 then -1 padding
    assert out[0].tolist() == [0, -1, -1, -1]
    for r in range(5):
        valid = [i for i in out[r].tolist() if i >= 0]
        assert valid == sorted(valid)  # ascending
        assert all(i <= r for i in valid)  # causal
        assert out[r].tolist()[len(valid) :] == [-1] * (
            topk - len(valid)
        )  # -1 at the end


def test_reference_ties_go_to_smaller_index():
    # identical keys -> identical scores; the smallest visible indices must win
    d, topk, t = 4, 3, 10
    q = torch.ones(1, 2, d)
    k = torch.ones(t, d)
    w = torch.ones(1, 2)
    starts, ends = torch.tensor([0], dtype=torch.int32), torch.tensor(
        [t], dtype=torch.int32
    )
    out = dt.reference_mqa_topk(q, k, w, starts, ends, topk)
    assert out.tolist() == [[0, 1, 2]]


@pytest.mark.skipif(HAS_AITER, reason="only checks the missing-aiter error path")
def test_aiter_backend_raises_when_unavailable():
    q = torch.zeros(2, 32, 128, dtype=torch.bfloat16)
    k = torch.zeros(4, 128, dtype=torch.bfloat16)
    w = torch.zeros(2, 32)
    with pytest.raises(RuntimeError, match="not importable"):
        dt.aiter_mqa_topk(q, k, w, 2, torch.arange(2))


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_AITER, reason="aiter not installed")
def test_aiter_topk_matches_torch_path_on_gpu():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    dev = torch.device("cuda")
    s, h, d, t, topk = 256, 32, 128, 1024, 128
    g = torch.Generator(device="cpu").manual_seed(5)
    q = torch.randn(s, h, d, generator=g).to(dev, torch.bfloat16)
    k = torch.randn(t, d, generator=g).to(dev, torch.bfloat16)
    w = torch.randn(s, h, generator=g).abs().to(dev) * (h**-0.5)
    pos = torch.arange(s, device=dev) + (t - s)
    ref = dt.indexer_topk(q, k, w, topk, pos, torch.arange(t, device=dev), d**-0.5)
    got = dt.aiter_mqa_topk(q, k, dt.fold_softmax_scale(w, d), topk, pos)
    assert got.shape == ref.shape and got.dtype == torch.int32
    # bf16 MFMA accumulation order differs from the fp32 torch path: allow boundary flips
    overlap = [
        len(a & b) / max(len(a), 1) for a, b in zip(_row_sets(got), _row_sets(ref))
    ]
    assert min(overlap) >= 0.9 and sum(overlap) / len(overlap) >= 0.99
    assert (got == -1).sum().item() == (ref == -1).sum().item()
