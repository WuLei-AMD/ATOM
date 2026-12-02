# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for the GLM-5.3 context-parallel sequence layout helpers."""

from __future__ import annotations

import importlib

import pytest

torch = pytest.importorskip("torch")
cp = importlib.import_module("atomrl.lumen.ops.glm53.cp")


def _megatron_zigzag_slice(seq: torch.Tensor, cp_size: int, rank: int) -> torch.Tensor:
    """Re-implementation of ``get_batch_on_this_cp_rank`` for a 1-D sequence."""
    chunks = seq.view(2 * cp_size, -1)
    return chunks[torch.tensor([rank, 2 * cp_size - rank - 1])].reshape(-1)


@pytest.mark.parametrize("cp_size", [2, 4, 8])
def test_zigzag_matches_megatron_batch_slicing(cp_size):
    s_local = 16
    seq = torch.arange(cp_size * s_local)
    for r in range(cp_size):
        pos = cp.cp_local_positions(s_local, cp_size, r, "zigzag", "cpu")
        assert torch.equal(seq[pos], _megatron_zigzag_slice(seq, cp_size, r))


def test_contiguous_layout():
    pos = cp.cp_local_positions(8, 4, 2, "contiguous", "cpu")
    assert pos.tolist() == list(range(16, 24))


@pytest.mark.parametrize("layout", cp.LAYOUTS)
@pytest.mark.parametrize("cp_size", [1, 2, 4])
def test_all_positions_is_permutation_and_inverse_roundtrips(layout, cp_size):
    s_local = 12
    allp = cp.cp_all_positions(s_local, cp_size, layout, "cpu")
    assert sorted(allp.tolist()) == list(range(cp_size * s_local))
    # rank-major rows reordered by `inv` are in natural order
    inv = cp.cp_natural_index(s_local, cp_size, layout, "cpu")
    rank_major = allp.clone()  # value at each rank-major row == its natural position
    assert torch.equal(rank_major.index_select(0, inv), torch.arange(cp_size * s_local))


def test_zigzag_balances_causal_work():
    # sum of (position + 1) is the dense-causal work; zigzag equalises it, contiguous not
    s_local, cp_size = 32, 4

    def work(layout):
        return [
            (cp.cp_local_positions(s_local, cp_size, r, layout, "cpu") + 1).sum().item()
            for r in range(cp_size)
        ]

    assert len(set(work("zigzag"))) == 1
    assert len(set(work("contiguous"))) == cp_size


def test_invalid_inputs():
    with pytest.raises(ValueError, match="even"):
        cp.cp_local_positions(7, 2, 0, "zigzag", "cpu")
    with pytest.raises(ValueError, match="unknown CP layout"):
        cp.cp_local_positions(8, 2, 0, "ring", "cpu")
