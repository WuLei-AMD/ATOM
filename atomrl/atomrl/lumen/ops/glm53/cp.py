# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Context-parallel sequence layout helpers for GLM-5.3 attention.

Two layouts of the *sequence* dimension across CP ranks are supported:

``zigzag``      Megatron's ``get_batch_on_this_cp_rank``: the sequence is cut into
                ``2 * cp`` equal chunks and rank ``r`` holds chunks ``r`` and
                ``2 * cp - 1 - r`` (load balanced for dense causal attention).
``contiguous``  rank ``r`` holds ``[r * s_local, (r + 1) * s_local)`` (DSV4 style).

``cp_all_positions`` gives the natural (global) position of every row of an
all-gather result (rank-major), so the gathered tensor can be reordered into
natural order with ``index_select(dim, argsort(positions))``.  With natural
order, DSA top-k indices are plain global positions on every rank.
"""

from __future__ import annotations

import torch

LAYOUTS = ("zigzag", "contiguous")


def _check_layout(layout: str) -> None:
    if layout not in LAYOUTS:
        raise ValueError(f"unknown CP layout {layout!r}, expected one of {LAYOUTS}")


def cp_local_positions(
    s_local: int, cp_size: int, cp_rank: int, layout: str, device
) -> torch.Tensor:
    """Global positions ``[s_local]`` (int64) of the tokens held by ``cp_rank``."""
    _check_layout(layout)
    if cp_size == 1:
        return torch.arange(s_local, device=device)
    if layout == "contiguous":
        return torch.arange(cp_rank * s_local, (cp_rank + 1) * s_local, device=device)
    if s_local % 2:
        raise ValueError(f"zigzag CP needs an even local length, got {s_local}")
    c = s_local // 2
    lo = torch.arange(cp_rank * c, (cp_rank + 1) * c, device=device)
    hi_chunk = 2 * cp_size - 1 - cp_rank
    hi = torch.arange(hi_chunk * c, (hi_chunk + 1) * c, device=device)
    return torch.cat([lo, hi])


def cp_all_positions(s_local: int, cp_size: int, layout: str, device) -> torch.Tensor:
    """Natural position of every rank-major row ``[cp * s_local]`` (a permutation)."""
    return torch.cat(
        [
            cp_local_positions(s_local, cp_size, r, layout, device)
            for r in range(cp_size)
        ]
    )


def cp_natural_index(s_local: int, cp_size: int, layout: str, device) -> torch.Tensor:
    """``inv`` such that ``rank_major.index_select(dim, inv)`` is in natural order."""
    return torch.argsort(cp_all_positions(s_local, cp_size, layout, device))


@torch.no_grad()
def gather_seq_natural(
    x: torch.Tensor, seq_dim: int, group, layout: str
) -> torch.Tensor:
    """All-gather ``x`` over the CP group along ``seq_dim`` and return natural order.

    No autograd (used for the frozen indexer keys).
    """
    cp = group.size()
    if cp == 1:
        return x
    x = x.contiguous()
    parts = [torch.empty_like(x) for _ in range(cp)]
    torch.distributed.all_gather(parts, x, group=group)
    rank_major = torch.cat(parts, dim=seq_dim)
    inv = cp_natural_index(x.shape[seq_dim], cp, layout, x.device)
    return rank_major.index_select(seq_dim, inv)
