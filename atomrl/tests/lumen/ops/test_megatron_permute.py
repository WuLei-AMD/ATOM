# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Lumen host-sync-free MoE permute ops vs Megatron's unfused reference."""

import pytest
import torch

from atomrl.lumen.ops.moe import megatron_permute as mp

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _routing(num_tokens, num_experts, topk, device):
    scores = torch.rand(num_tokens, num_experts, device=device)
    idx = scores.topk(topk, dim=1).indices
    routing_map = torch.zeros(num_tokens, num_experts, dtype=torch.bool, device=device)
    routing_map.scatter_(1, idx, True)
    probs = torch.softmax(torch.randn(num_tokens, num_experts, device=device), dim=1)
    return routing_map, probs * routing_map


def _ref_permute(tokens, routing_map, probs):
    num_tokens, num_experts = routing_map.shape
    mask = routing_map.t().contiguous()
    token_idx = torch.arange(num_tokens, device=tokens.device).unsqueeze(0).expand(num_experts, -1)
    sorted_indices = token_idx.masked_select(mask)
    return (
        tokens.index_select(0, sorted_indices),
        probs.t().contiguous().masked_select(mask),
        sorted_indices,
    )


def _ref_unpermute(rows, sorted_indices, shape):
    out = torch.zeros(shape, dtype=torch.float32, device=rows.device)
    out.index_add_(0, sorted_indices, rows.float())
    return out.to(rows.dtype)


@pytest.mark.parametrize("num_tokens,num_experts,topk", [(64, 8, 2), (1024, 128, 8)])
def test_permute_unpermute_matches_reference(num_tokens, num_experts, topk):
    torch.manual_seed(0)
    device = "cuda"
    hidden = 256
    routing_map, probs = _routing(num_tokens, num_experts, topk, device)
    tokens = torch.randn(num_tokens, hidden, device=device, dtype=torch.bfloat16)

    ref_rows, ref_probs, ref_idx = _ref_permute(tokens, routing_map, probs)

    x = tokens.clone().requires_grad_(True)
    p = probs.clone().requires_grad_(True)
    rows, rows_probs, pmap = mp.fused_permute_with_probs(x, p, routing_map, num_tokens * topk)
    torch.testing.assert_close(rows, ref_rows, rtol=0, atol=0)
    torch.testing.assert_close(rows_probs, ref_probs, rtol=0, atol=0)
    torch.testing.assert_close(pmap.sorted_tokens, ref_idx, rtol=0, atol=0)

    out = mp.fused_unpermute(rows * 2, pmap, restore_shape=tokens.shape)
    torch.testing.assert_close(out, _ref_unpermute(ref_rows * 2, ref_idx, tokens.shape))

    grad_rows = torch.randn_like(rows)
    grad_probs = torch.randn_like(rows_probs)
    torch.autograd.backward((rows, rows_probs), (grad_rows, grad_probs))
    torch.testing.assert_close(x.grad, _ref_unpermute(grad_rows, ref_idx, tokens.shape))
    ref_grad_p = torch.zeros(num_experts, num_tokens, device=device)
    ref_grad_p.masked_scatter_(routing_map.t(), grad_probs)
    torch.testing.assert_close(p.grad, ref_grad_p.t())

    y = rows.detach().requires_grad_(True)
    g = torch.randn_like(tokens)
    mp.fused_unpermute(y, pmap, restore_shape=tokens.shape).backward(g)
    torch.testing.assert_close(y.grad, g.index_select(0, ref_idx), rtol=0, atol=0)


def test_unpermute_merging_probs():
    torch.manual_seed(1)
    routing_map, probs = _routing(128, 16, 4, "cuda")
    tokens = torch.randn(128, 64, device="cuda")
    rows, _, pmap = mp.fused_permute_with_probs(tokens, probs, routing_map, 128 * 4)
    _, ref_probs, ref_idx = _ref_permute(tokens, routing_map, probs)
    out = mp.fused_unpermute(rows, pmap, merging_probs=probs, restore_shape=tokens.shape)
    ref = _ref_unpermute(rows * ref_probs.unsqueeze(-1), ref_idx, tokens.shape)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_sort_chunks_matches_reference():
    torch.manual_seed(2)
    ep, local = 8, 16
    split_sizes = torch.randint(0, 50, (ep * local,), device="cuda")
    split_sizes[3] = 0
    rows = int(split_sizes.sum())
    x = torch.randn(rows, 32, device="cuda", requires_grad=True)
    probs = torch.rand(rows, device="cuda", requires_grad=True)
    sorted_idxs = torch.arange(ep * local, device="cuda").reshape(-1, local).T.ravel()

    chunks = torch.split(x.detach(), split_sizes.tolist())
    ref = torch.cat([chunks[i] for i in sorted_idxs.tolist()])
    out, out_probs = mp.fused_sort_chunks_by_index_with_probs(x, probs, split_sizes, sorted_idxs)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)

    # Restoring with the transposed sizes and inverse order is the identity.
    restore = torch.arange(ep * local, device="cuda").reshape(local, -1).T.ravel()
    back = mp.fused_sort_chunks_by_index(
        out, split_sizes.view(ep, local).T.ravel(), restore
    )
    torch.testing.assert_close(back, x.detach(), rtol=0, atol=0)

    g = torch.randn_like(out)
    torch.autograd.backward((out, out_probs), (g, torch.ones_like(out_probs)))
    g_chunks = torch.split(g, split_sizes.index_select(0, sorted_idxs).tolist())
    ref_grad = [None] * (ep * local)
    for pos, chunk in zip(sorted_idxs.tolist(), g_chunks):
        ref_grad[pos] = chunk
    torch.testing.assert_close(x.grad, torch.cat(ref_grad), rtol=0, atol=0)
    torch.testing.assert_close(probs.grad, torch.ones_like(probs))


def test_no_host_sync():
    routing_map, probs = _routing(512, 32, 4, "cuda")
    tokens = torch.randn(512, 64, device="cuda", dtype=torch.bfloat16)
    split_sizes = torch.randint(1, 9, (32,), device="cuda")
    chunk_in = torch.randn(int(split_sizes.sum()), 64, device="cuda")
    sorted_idxs = torch.randperm(32, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        rows, _, pmap = mp.fused_permute_with_probs(tokens, probs, routing_map, 512 * 4)
        mp.fused_unpermute(rows, pmap, restore_shape=tokens.shape)
        mp.fused_sort_chunks_by_index(chunk_in, split_sizes, sorted_idxs)
    finally:
        torch.cuda.set_sync_debug_mode("default")
