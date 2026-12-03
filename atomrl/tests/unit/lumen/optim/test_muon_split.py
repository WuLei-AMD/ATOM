# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for Muon / Muon Split and the GLM-5.3 optimizer routing."""

from __future__ import annotations

import importlib

import pytest

torch = pytest.importorskip("torch")

muon = importlib.import_module("atomrl.lumen.optim.muon")
glm_optim = importlib.import_module("atomrl.lumen.models.glm53.optim")


def _rand(rows, cols, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, cols, generator=g, dtype=torch.float64)


@pytest.mark.parametrize("shape", [(32, 64), (64, 32), (48, 48)])
def test_newton_schulz_pushes_singular_values_toward_one(shape):
    x = muon.newton_schulz(_rand(*shape), steps=5)
    s = torch.linalg.svdvals(x.double())
    assert s.min() > 0.5 and s.max() < 1.5, (s.min(), s.max())


def test_newton_schulz_batched_equals_loop():
    g = torch.stack([_rand(16, 24, seed=i) for i in range(3)])
    batched = muon.newton_schulz(g, steps=5)
    looped = torch.stack([muon.newton_schulz(gi, steps=5) for gi in g])
    # fp32 batched matmul vs per-matrix matmul differ by rounding only
    torch.testing.assert_close(batched, looped, rtol=1e-5, atol=1e-5)


def test_spectral_scale_formula():
    assert muon.spectral_scale(64, 32) == pytest.approx(2.0**0.5)
    assert muon.spectral_scale(32, 64) == pytest.approx(1.0)


def test_single_block_split_equals_plain_muon():
    u = _rand(24, 16)
    plain = muon.orthogonalize(u, 1, None)
    split = muon.orthogonalize(u, 1, (24,))
    torch.testing.assert_close(plain, split)


def test_heads_are_orthogonalized_independently():
    n_heads, sizes, cols = 4, (6, 4), 10
    u = _rand(n_heads * sum(sizes), cols)
    base = muon.orthogonalize(u, n_heads, sizes)
    # perturb head 0 only: heads 1..3 must not move at all
    u2 = u.clone()
    u2[: sum(sizes)] += 3.0
    out = muon.orthogonalize(u2, n_heads, sizes)
    hb = sum(sizes)
    torch.testing.assert_close(out[hb:], base[hb:], rtol=0, atol=0)
    assert not torch.allclose(out[:hb], base[:hb])


def test_parts_of_a_head_are_orthogonalized_independently():
    # K part (first 6 rows) and V part (last 4 rows) of one head are separate matrices
    n_heads, sizes, cols = 2, (6, 4), 10
    u = _rand(n_heads * sum(sizes), cols)
    base = muon.orthogonalize(u, n_heads, sizes)
    u2 = u.clone()
    u2[6:10] += 5.0  # head 0, V part only
    out = muon.orthogonalize(u2, n_heads, sizes)
    torch.testing.assert_close(out[:6], base[:6], rtol=0, atol=0)  # K part unchanged
    assert not torch.allclose(out[6:10], base[6:10])


def test_split_differs_from_unsplit():
    u = _rand(24, 16)
    assert not torch.allclose(
        muon.orthogonalize(u, 4, (6,)), muon.orthogonalize(u, 1, None)
    )


def test_tp_head_sharding_is_exact():
    # column-parallel shards hold whole heads, so per-shard orthogonalization must
    # reproduce the full-matrix result with no communication
    n_heads, sizes, cols = 8, (6, 4), 12
    u = _rand(n_heads * sum(sizes), cols)
    full = muon.orthogonalize(u, n_heads, sizes)
    hb = sum(sizes)
    shards = [u[r * 4 * hb : (r + 1) * 4 * hb] for r in range(2)]  # 4 heads per rank
    local = torch.cat([muon.orthogonalize(s, 4, sizes) for s in shards])
    torch.testing.assert_close(full, local, rtol=0, atol=0)


def test_orthogonalize_validates_layout():
    with pytest.raises(ValueError):
        muon.orthogonalize(_rand(10, 4), 2, (3,))  # 2*3 != 10
    with pytest.raises(ValueError):
        muon.orthogonalize(_rand(8, 4), 2, None)  # heads without sizes
    with pytest.raises(ValueError):
        muon.orthogonalize(torch.zeros(2, 3, 4), 1, None)  # not 2-D


def test_muon_step_moves_toward_minimum_and_keeps_shape():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(16, 12))
    target = torch.randn(16, 12)
    # momentum 0 so each step is exactly one orthogonal update of Frobenius norm ~ sqrt(12)*lr
    opt = muon.Muon([muon.layout_group([w], None, None, lr=0.02, momentum=0.0)])
    dist0 = (w - target).norm().item()
    for _ in range(30):
        opt.zero_grad()
        loss = ((w - target) ** 2).sum()
        loss.backward()
        opt.step()
    assert w.shape == (16, 12)
    assert (w - target).norm().item() < dist0


def test_muon_momentum_buffer_is_stored():
    w = torch.nn.Parameter(torch.randn(8, 6))
    opt = muon.Muon([muon.layout_group([w], None, None, lr=0.1)])
    w.grad = torch.ones_like(w)
    opt.step()
    buf = opt.state[w]["momentum_buffer"]
    torch.testing.assert_close(buf, torch.ones_like(w))


def _glm_cfg(split=True):
    # tiny head geometry, same routing rules as GLM-5.3 (nope 192 / rope 64 / v 256)
    return glm_optim.GLM53MuonConfig(
        qk_nope_head_dim=6, qk_rope_head_dim=2, v_head_dim=4, split=split
    )


def _named(*items):
    return [(n, torch.nn.Parameter(torch.randn(*shape))) for n, shape in items]


def test_routing_matches_glm53_rules():
    cfg = _glm_cfg()
    q_up, kv_up = 4 * 8, 4 * 10  # 4 heads: q_head_dim 8, nope+v 10
    named = _named(
        ("layers.0.self_attention.linear_q_up_proj.weight", (q_up, 16)),
        ("layers.0.self_attention.linear_kv_up_proj.weight", (kv_up, 12)),
        ("layers.0.self_attention.linear_kv_down_proj.weight", (12, 16)),
        ("layers.0.self_attention.linear_proj.weight", (16, 16)),
        ("layers.0.mlp.experts.7.gate_proj.weight", (8, 16)),
        ("layers.0.mlp.gate.weight", (4, 16)),
        ("layers.0.mlp.router.weight", (4, 16)),
        ("embedding.word_embeddings.weight", (30, 16)),
        ("output_layer.weight", (30, 16)),
        ("layers.0.input_layernorm.weight", (16,)),
        ("layers.0.self_attention.linear_q_up_proj.bias", (16,)),
    )
    named.append(
        (
            "layers.0.self_attention.indexer.wq_b.weight",
            torch.nn.Parameter(torch.randn(4, 4), requires_grad=False),
        )
    )
    opt = glm_optim.GLM53Optimizer(named, cfg)
    r = opt.routing
    assert r["layers.0.self_attention.linear_q_up_proj.weight"] == "muon-split(8,)"
    assert r["layers.0.self_attention.linear_kv_up_proj.weight"] == "muon-split(6, 4)"
    assert r["layers.0.self_attention.linear_kv_down_proj.weight"] == "muon"
    assert r["layers.0.self_attention.linear_proj.weight"] == "muon"
    assert r["layers.0.mlp.experts.7.gate_proj.weight"] == "muon"
    assert r["layers.0.mlp.router.weight"] == "adamw"
    assert r["layers.0.mlp.gate.weight"] == "adamw"
    assert r["embedding.word_embeddings.weight"] == "adamw"
    assert r["output_layer.weight"] == "adamw"
    assert r["layers.0.input_layernorm.weight"] == "adamw"
    assert r["layers.0.self_attention.linear_q_up_proj.bias"] == "adamw"
    assert (
        "layers.0.self_attention.indexer.wq_b.weight" not in r
    )  # frozen: not optimized
    # split groups derive the head count from the (TP-local) shape
    heads = sorted(
        g["n_heads"] for g in opt.muon.param_groups if g["sizes"] is not None
    )
    assert heads == [4, 4]


def test_split_false_routes_up_projections_to_plain_muon():
    opt = glm_optim.GLM53Optimizer(
        _named(("a.linear_kv_up_proj.weight", (40, 12))), _glm_cfg(split=False)
    )
    assert opt.routing["a.linear_kv_up_proj.weight"] == "muon"


def test_glm53_optimizer_step_updates_all_routed_params():
    torch.manual_seed(1)
    named = _named(
        ("a.linear_q_up_proj.weight", (32, 16)),
        ("a.linear_kv_up_proj.weight", (40, 12)),
        ("a.mlp.gate_proj.weight", (8, 16)),
        ("a.input_layernorm.weight", (16,)),
    )
    before = {n: p.detach().clone() for n, p in named}
    opt = glm_optim.GLM53Optimizer(named, _glm_cfg())
    for _, p in named:
        p.grad = torch.randn_like(p)
    opt.step()
    for n, p in named:
        assert not torch.equal(before[n], p.detach()), n
    summary = opt.named_routing_summary()
    assert summary["muon"] == 1 and summary["adamw"] == 1
    assert summary["muon-split(8,)"] == 1 and summary["muon-split(6, 4)"] == 1


def test_glm53_optimizer_with_no_muon_params():
    named = _named(("embedding.weight", (10, 4)), ("norm.weight", (4,)))
    opt = glm_optim.GLM53Optimizer(named, _glm_cfg())
    assert opt.muon is None
    for _, p in named:
        p.grad = torch.ones_like(p)
    opt.step()
    opt.zero_grad()
    assert all(p.grad is None for _, p in named)
