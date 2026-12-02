# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Host-sync-free MoE permutation with Transformer Engine's call signatures.

Megatron-Core enables ``--moe-permute-fusion`` only when TE provides
``fused_permute``, ``fused_unpermute`` and ``fused_sort_chunks_by_index``.
Without them the alltoall dispatcher falls back to ``masked_select`` and a
host-side ``split``/``cat`` loop, both of which block on a D2H copy every MoE
layer and serialize the EP all-to-all overlap.

These replacements keep every index on the device. They require dropless
routing (``num_out_tokens == num_tokens * topk``), which is what Megatron uses
when neither a capacity factor nor router padding is configured. Every
gather has a precomputed inverse, so neither direction uses atomics.

The ``row_id_map`` returned by :func:`fused_permute` is an opaque
:class:`PermuteMap` that only :func:`fused_unpermute` consumes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl

__all__ = [
    "PermuteMap",
    "fused_permute",
    "fused_permute_with_probs",
    "fused_sort_chunks_by_index",
    "fused_sort_chunks_by_index_with_probs",
    "fused_unpermute",
]


@dataclass
class PermuteMap:
    """Index maps between token order and expert-major order.

    ``sorted_tokens[p]`` is the source token of permuted row ``p``;
    ``row_pos[t, k]`` is the permuted row holding token ``t``'s ``k``-th
    expert (experts ascending), ``row_expert[t, k]`` is that expert, and
    ``prob_index[p]`` is the flat ``[tokens, experts]`` index of row ``p``.
    """

    sorted_tokens: torch.Tensor
    row_pos: torch.Tensor
    row_expert: torch.Tensor
    prob_index: torch.Tensor


# ── Triton kernels ──────────────────────────────────────────────────────────


@triton.jit
def _block_colsum_kernel(rmap_ptr, blocksum_ptr, T, E, BLOCK_T: tl.constexpr, BLOCK_E: tl.constexpr):
    b = tl.program_id(0)
    t = b * BLOCK_T + tl.arange(0, BLOCK_T)
    e = tl.arange(0, BLOCK_E)
    m2 = (t < T)[:, None] & (e < E)[None, :]
    sel = tl.load(rmap_ptr + t[:, None].to(tl.int64) * E + e[None, :], mask=m2, other=0) != 0
    tl.store(blocksum_ptr + b * BLOCK_E + e, tl.sum((sel & m2).to(tl.int32), axis=0))


@triton.jit
def _build_map_kernel(
    rmap_ptr,
    blocksum_ptr,
    row_pos_ptr,
    row_expert_ptr,
    sorted_tokens_ptr,
    prob_index_ptr,
    T,
    E,
    num_blocks,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    b = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    # Per-expert totals and the counts of earlier row blocks (column scan).
    total = tl.zeros([BLOCK_E], dtype=tl.int32)
    prefix = tl.zeros([BLOCK_E], dtype=tl.int32)
    for b0 in range(0, num_blocks, BLOCK_B):
        bb = b0 + tl.arange(0, BLOCK_B)
        tile = tl.load(
            blocksum_ptr + bb[:, None] * BLOCK_E + e[None, :],
            mask=(bb < num_blocks)[:, None],
            other=0,
        )
        total += tl.sum(tile, axis=0)
        prefix += tl.sum(tl.where((bb < b)[:, None], tile, 0), axis=0)
    # Expert-major order: rows grouped by expert, tokens ascending inside it.
    expert_start = tl.cumsum(total, axis=0) - total

    t = b * BLOCK_T + tl.arange(0, BLOCK_T)
    m2 = (t < T)[:, None] & (e < E)[None, :]
    flat = t[:, None].to(tl.int64) * E + e[None, :]
    sel = (tl.load(rmap_ptr + flat, mask=m2, other=0) != 0) & m2
    sel_i = sel.to(tl.int32)
    rank = tl.cumsum(sel_i, axis=1) - 1
    before = tl.cumsum(sel_i, axis=0) - sel_i + prefix[None, :]
    dest = (expert_start[None, :] + before).to(tl.int64)
    slot = t[:, None].to(tl.int64) * K + rank
    tl.store(row_pos_ptr + slot, dest, mask=sel)
    tl.store(row_expert_ptr + slot, (e[None, :] + 0 * t[:, None]).to(tl.int64), mask=sel)
    tl.store(sorted_tokens_ptr + dest, (t[:, None] + 0 * e[None, :]).to(tl.int64), mask=sel)
    tl.store(prob_index_ptr + dest, flat, mask=sel)


@triton.jit
def _gather_sum_kernel(
    src_ptr,
    index_ptr,
    out_ptr,
    H,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    hmask = h < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(K):
        row = tl.load(index_ptr + t * K + k)
        acc += tl.load(src_ptr + row * H + h, mask=hmask, other=0.0).to(tl.float32)
    tl.store(out_ptr + t * H + h, acc.to(out_ptr.dtype.element_ty), mask=hmask)


@triton.jit
def _sort_chunks_index_kernel(
    split_ptr,
    order_ptr,
    src_ptr,
    N,
    C,
    INVERSE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Chunk j of the sorted layout is chunk order[j] of the original layout.
    # Each program rebuilds the chunk offsets from the C-sized inputs.
    c = tl.arange(0, BLOCK_C)
    cmask = c < C
    sizes = tl.load(split_ptr + c, mask=cmask, other=0).to(tl.int32)
    order = tl.load(order_ptr + c, mask=cmask, other=0).to(tl.int32)
    sorted_sizes = tl.load(split_ptr + order, mask=cmask, other=0).to(tl.int32)
    sorted_start = tl.cumsum(sorted_sizes, axis=0) - sorted_sizes
    orig_start = tl.sum(tl.where(c[None, :] < order[:, None], sizes[None, :], 0), axis=1)
    if INVERSE:
        out_start = orig_start
        in_start = sorted_start
    else:
        out_start = sorted_start
        in_start = orig_start

    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    inside = (
        (rows[:, None] >= out_start[None, :])
        & (rows[:, None] < out_start[None, :] + sorted_sizes[None, :])
        & cmask[None, :]
    )
    shift = tl.sum(tl.where(inside, (in_start - out_start)[None, :], 0), axis=1)
    tl.store(src_ptr + rows, (rows + shift).to(tl.int64), mask=rows < N)


# ── Launchers ───────────────────────────────────────────────────────────────


def _build_permute_map(routing_map: torch.Tensor, num_out_tokens) -> PermuteMap:
    if routing_map.dim() != 2:
        raise ValueError(f"routing_map must be [tokens, experts], got {tuple(routing_map.shape)}")
    num_tokens, num_experts = routing_map.shape
    if num_out_tokens is None or torch.is_tensor(num_out_tokens):
        raise ValueError(
            "Lumen fused_permute needs a static num_out_tokens (dropless routing); "
            "capacity factors and router padding are not supported"
        )
    num_out_tokens = int(num_out_tokens)
    device = routing_map.device
    if num_tokens == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return PermuteMap(empty, empty.view(0, 0), empty.view(0, 0), empty)
    if num_out_tokens % num_tokens:
        raise ValueError(
            f"num_out_tokens={num_out_tokens} is not a multiple of num_tokens={num_tokens}; "
            "Lumen fused_permute supports dropless top-k routing only"
        )
    topk = num_out_tokens // num_tokens

    rmap = routing_map.contiguous()
    rmap_u8 = rmap.view(torch.uint8) if rmap.dtype == torch.bool else (rmap != 0).view(torch.uint8)
    block_e = triton.next_power_of_2(num_experts)
    block_t = max(1, 4096 // block_e)
    num_blocks = triton.cdiv(num_tokens, block_t)
    blocksum = torch.empty(num_blocks, block_e, dtype=torch.int32, device=device)
    _block_colsum_kernel[(num_blocks,)](
        rmap_u8, blocksum, num_tokens, num_experts, BLOCK_T=block_t, BLOCK_E=block_e,
    )
    row_pos = torch.empty(num_tokens, topk, dtype=torch.long, device=device)
    row_expert = torch.empty_like(row_pos)
    sorted_tokens = torch.empty(num_out_tokens, dtype=torch.long, device=device)
    prob_index = torch.empty_like(sorted_tokens)
    _build_map_kernel[(num_blocks,)](
        rmap_u8, blocksum, row_pos, row_expert, sorted_tokens, prob_index,
        num_tokens, num_experts, num_blocks,
        K=topk, BLOCK_T=block_t, BLOCK_E=block_e, BLOCK_B=max(1, 4096 // block_e),
    )
    return PermuteMap(sorted_tokens, row_pos, row_expert, prob_index)


def _gather_sum(src: torch.Tensor, row_pos: torch.Tensor) -> torch.Tensor:
    src = src.contiguous()
    num_tokens, topk = row_pos.shape
    hidden = src.size(-1)
    out = src.new_empty(num_tokens, hidden)
    if num_tokens:
        block_h = min(1024, triton.next_power_of_2(hidden))
        _gather_sum_kernel[(num_tokens, triton.cdiv(hidden, block_h))](
            src, row_pos, out, hidden, K=topk, BLOCK_H=block_h,
        )
    return out


def _sort_chunks_index(split_sizes, order, rows, device, inverse):
    src = torch.empty(rows, dtype=torch.long, device=device)
    if rows:
        chunks = split_sizes.numel()
        _sort_chunks_index_kernel[(triton.cdiv(rows, 256),)](
            split_sizes.to(device=device), order.to(device=device), src, rows, chunks,
            INVERSE=inverse, BLOCK_R=256, BLOCK_C=triton.next_power_of_2(chunks), num_warps=8,
        )
    return src


def _sort_chunks(x, probs, split_sizes, order, inverse):
    src = _sort_chunks_index(split_sizes, order, x.size(0), x.device, inverse)
    out = x.index_select(0, src)
    return out, probs.index_select(0, src) if probs is not None else None


# ── Autograd functions ──────────────────────────────────────────────────────


class _PermuteTokens(torch.autograd.Function):
    """Replicate each token to its ``topk`` expert rows."""

    @staticmethod
    def forward(ctx, tokens, sorted_tokens, row_pos):
        ctx.save_for_backward(row_pos)
        return tokens.index_select(0, sorted_tokens)

    @staticmethod
    def backward(ctx, grad):
        (row_pos,) = ctx.saved_tensors
        return _gather_sum(grad, row_pos), None, None


class _UnpermuteTokens(torch.autograd.Function):
    """Sum each token's ``topk`` expert rows back into token order."""

    @staticmethod
    def forward(ctx, rows, sorted_tokens, row_pos):
        ctx.save_for_backward(sorted_tokens)
        return _gather_sum(rows, row_pos)

    @staticmethod
    def backward(ctx, grad):
        (sorted_tokens,) = ctx.saved_tensors
        return grad.index_select(0, sorted_tokens), None, None


class _GatherFlat(torch.autograd.Function):
    """``out = x.view(-1)[index]`` for an injective ``index``."""

    @staticmethod
    def forward(ctx, x, index):
        ctx.save_for_backward(index)
        ctx.shape = x.shape
        return x.reshape(-1).index_select(0, index)

    @staticmethod
    def backward(ctx, grad):
        (index,) = ctx.saved_tensors
        grad_x = grad.new_zeros(ctx.shape.numel())
        grad_x.index_copy_(0, index, grad)
        return grad_x.view(ctx.shape), None


class _GatherRows(torch.autograd.Function):
    """``out = x[index]`` for a bijective ``index``; backward gathers with the inverse."""

    @staticmethod
    def forward(ctx, x, index, inverse):
        ctx.save_for_backward(inverse)
        return x.index_select(0, index)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        return grad.index_select(0, inverse), None, None


class _SortChunks(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, probs, split_sizes, order):
        ctx.save_for_backward(split_sizes, order)
        ctx.probs_dtype = probs.dtype if probs is not None else None
        return _sort_chunks(x, probs, split_sizes, order, inverse=False)

    @staticmethod
    def backward(ctx, grad, grad_probs):
        split_sizes, order = ctx.saved_tensors
        has_probs = ctx.probs_dtype is not None
        if has_probs and grad_probs is None:
            grad_probs = grad.new_zeros(grad.size(0), dtype=ctx.probs_dtype)
        gx, gp = _sort_chunks(
            grad, grad_probs if has_probs else None, split_sizes, order, inverse=True
        )
        return gx, gp, None, None


# ── Public API (Transformer Engine signatures) ──────────────────────────────


def fused_permute(tokens: torch.Tensor, routing_map: torch.Tensor, num_out_tokens=None):
    """Expert-major permutation. Returns ``(permuted_tokens, row_id_map)``."""
    pmap = _build_permute_map(routing_map, num_out_tokens)
    permuted = _PermuteTokens.apply(tokens, pmap.sorted_tokens, pmap.row_pos)
    return permuted, pmap


def fused_permute_with_probs(
    tokens: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor, num_out_tokens=None
):
    """Expert-major permutation of tokens and their routing probabilities."""
    pmap = _build_permute_map(routing_map, num_out_tokens)
    permuted = _PermuteTokens.apply(tokens, pmap.sorted_tokens, pmap.row_pos)
    return permuted, _GatherFlat.apply(probs, pmap.prob_index), pmap


def fused_unpermute(
    permuted_tokens: torch.Tensor,
    row_id_map: PermuteMap,
    merging_probs: Optional[torch.Tensor] = None,
    restore_shape: Optional[torch.Size] = None,
):
    """Inverse of :func:`fused_permute`, optionally weighting rows by ``merging_probs``."""
    if not isinstance(row_id_map, PermuteMap):
        raise TypeError("fused_unpermute expects the row_id_map returned by Lumen fused_permute")
    num_tokens, topk = row_id_map.row_pos.shape
    if restore_shape is not None and restore_shape[0] != num_tokens:
        raise ValueError(f"restore_shape {tuple(restore_shape)} does not match {num_tokens} tokens")
    if merging_probs is None:
        return _UnpermuteTokens.apply(permuted_tokens, row_id_map.sorted_tokens, row_id_map.row_pos)

    rows = row_id_map.row_pos.reshape(-1)
    inverse = torch.empty_like(rows)
    inverse.scatter_(0, rows, torch.arange(rows.numel(), device=rows.device))
    gathered = _GatherRows.apply(permuted_tokens, rows, inverse)
    weights = merging_probs.gather(1, row_id_map.row_expert).to(torch.float32)
    out = (gathered.view(num_tokens, topk, -1).float() * weights.unsqueeze(-1)).sum(dim=1)
    return out.to(permuted_tokens.dtype)


def fused_sort_chunks_by_index(
    input: torch.Tensor, split_sizes: torch.Tensor, sorted_idxs: torch.Tensor
):
    """Reorder row chunks of ``input`` (sizes ``split_sizes``) into ``sorted_idxs`` order."""
    out, _ = _SortChunks.apply(input, None, split_sizes, sorted_idxs)
    return out


def fused_sort_chunks_by_index_with_probs(
    input: torch.Tensor,
    probs: torch.Tensor,
    split_sizes: torch.Tensor,
    sorted_idxs: torch.Tensor,
):
    """:func:`fused_sort_chunks_by_index` applied to tokens and probabilities."""
    return _SortChunks.apply(input, probs, split_sizes, sorted_idxs)
