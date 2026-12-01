# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU unit tests for the GLM-5.3 M1 building blocks (need torch; megatron for spec)."""

from __future__ import annotations

import importlib

import pytest

torch = pytest.importorskip("torch")


def _load(name: str):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:  # CPU CI has no AITER / (py3.10) no Megatron
        if (e.name or "").split(".")[0] in ("aiter", "megatron"):
            pytest.skip(f"{e.name} not installed")
        raise


def test_indexer_source_layers():
    share = _load("atomrl.lumen.models.glm53.megatron.index_share")
    types = ["full", "full", "full", "shared", "shared", "shared", "full", "shared"]
    assert share.indexer_source_layers(types) == [0, 1, 2, 2, 2, 2, 6, 6]
    with pytest.raises(ValueError):
        share.indexer_source_layers(["shared", "full"])
    with pytest.raises(ValueError):
        share.indexer_source_layers(["full", "bogus"])


def test_index_share_state_keyed_by_layer():
    share = _load("atomrl.lumen.models.glm53.megatron.index_share")
    st = share.IndexShareState()
    a, b = torch.tensor([1]), torch.tensor([2])
    st.put(2, a)
    st.put(6, b)
    # recompute of a shared layer reads *its* source, not the last writer
    assert st.get(2) is a and st.get(6) is b
    with pytest.raises(RuntimeError):
        st.get(3)
    st.force(2, b)
    assert st.forced(2) is b and st.forced(6) is None
    st.clear()
    assert st.forced(2) is None


def test_interleaved_rope_matches_pairwise_rotation():
    rope = _load("atomrl.lumen.ops.glm53.rope")
    s, d = 7, 8
    x = torch.randn(s, 3, d)
    pos = torch.arange(s)
    cos, sin = rope.interleaved_rope_cos_sin(pos, d, 8_000_000.0)
    out = rope.apply_interleaved_rope(x, cos, sin)
    # reference: rotate each (x[2i], x[2i+1]) pair, output laid out as [firsts | seconds]
    inv = 1.0 / (8_000_000.0 ** (torch.arange(0, d, 2).float() / d))
    ang = pos[:, None].float() * inv[None, :]
    c, sn = ang.cos()[:, None, :], ang.sin()[:, None, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    ref = torch.cat([x1 * c - x2 * sn, x2 * c + x1 * sn], dim=-1)
    torch.testing.assert_close(out, ref)
    # rotation preserves the norm of every pair
    torch.testing.assert_close(out.norm(dim=-1), x.norm(dim=-1))


def test_indexer_topk_matches_naive_and_masks_future():
    ix = _load("atomrl.lumen.models.glm53.megatron.indexer")
    torch.manual_seed(0)
    s, h, d, topk = 12, 4, 16, 5
    q, k = torch.randn(s, h, d), torch.randn(s, d)
    w = torch.randn(s, h).abs()
    pos = torch.arange(s)
    scale = d**-0.5
    got = ix.indexer_topk(q, k, w, topk, pos, pos, scale)
    score = torch.einsum(
        "sh,sht->st", w, torch.relu(torch.einsum("shd,td->sht", q, k) * scale)
    )
    score = score.masked_fill(pos[None, :] > pos[:, None], float("-inf"))
    val, idx = score.topk(topk, dim=-1)
    ref = idx.int().masked_fill(val == float("-inf"), -1)
    assert got.dtype == torch.int32 and got.shape == (s, topk)
    for r in range(s):
        assert set(got[r].tolist()) == set(ref[r].tolist())
    # early rows have < topk visible keys: the rest must be -1, never a future index
    assert (got[0] == -1).sum() == topk - 1
    assert all(0 <= i <= r for r in range(s) for i in got[r].tolist() if i >= 0)


def _fake_layer(moe: bool, n_exp: int = 3, h: int = 4, i: int = 2):
    t = lambda *shape: torch.randn(*shape)
    raw = {
        "input_layernorm.weight": t(h),
        "post_attention_layernorm.weight": t(h),
        "self_attn.q_a_proj.weight": t(3, h),
        "self_attn.q_a_layernorm.weight": t(3),
        "self_attn.q_b_proj.weight": t(5, 3),
        "self_attn.kv_a_proj_with_mqa.weight": t(4, h),
        "self_attn.kv_a_layernorm.weight": t(3),
        "self_attn.kv_b_proj.weight": t(6, 3),
        "self_attn.o_proj.weight": t(h, 5),
        "self_attn.indexer.wq_b.weight": t(4, 3),
        "self_attn.indexer.wk.weight": t(2, h),
        "self_attn.indexer.k_norm.weight": t(2),
        "self_attn.indexer.k_norm.bias": t(2),
        "self_attn.indexer.weights_proj.weight": t(2, h),
    }
    if not moe:
        raw.update(
            {
                "mlp.gate_proj.weight": t(i, h),
                "mlp.up_proj.weight": t(i, h),
                "mlp.down_proj.weight": t(h, i),
            }
        )
    else:
        raw.update(
            {
                "mlp.gate.weight": t(n_exp, h),
                "mlp.gate.e_score_correction_bias": t(n_exp),
                "mlp.shared_experts.gate_proj.weight": t(i, h),
                "mlp.shared_experts.up_proj.weight": t(i, h),
                "mlp.shared_experts.down_proj.weight": t(h, i),
            }
        )
        for e in range(n_exp):
            raw[f"mlp.experts.{e}.gate_proj.weight"] = t(i, h)
            raw[f"mlp.experts.{e}.up_proj.weight"] = t(i, h)
            raw[f"mlp.experts.{e}.down_proj.weight"] = t(h, i)
    return raw


@pytest.mark.parametrize("moe", [False, True])
def test_hf_megatron_layer_mapping_roundtrip(moe):
    io = _load("atomrl.lumen.models.glm53.checkpoint.hf_layer_io")
    raw = _fake_layer(moe)
    mega = io.raw_to_megatron(raw)
    back = io.megatron_to_raw(mega)
    assert set(back) == set(raw)
    for k in raw:
        torch.testing.assert_close(back[k], raw[k])
    # gate is the first half of fc1 (HF chunk order)
    fc1 = mega[
        "mlp.shared_experts.linear_fc1.weight" if moe else "mlp.linear_fc1.weight"
    ]
    gate = raw["mlp.shared_experts.gate_proj.weight" if moe else "mlp.gate_proj.weight"]
    torch.testing.assert_close(fc1[: gate.shape[0]], gate)


def test_raw_to_megatron_rejects_unmapped_tensor():
    io = _load("atomrl.lumen.models.glm53.checkpoint.hf_layer_io")
    raw = _fake_layer(False)
    raw["self_attn.surprise.weight"] = torch.zeros(1)
    with pytest.raises(KeyError):
        io.raw_to_megatron(raw)


def test_spec_layer_pattern_matches_checkpoint():
    pytest.importorskip("megatron.core")
    import json
    import os

    cfg_path = os.environ.get("GLM53_CKPT_CONFIG", "/work/out/config.json")
    if not os.path.exists(cfg_path):
        pytest.skip(f"no GLM-5.3 config at {cfg_path}")
    spec_mod = _load("atomrl.lumen.models.glm53.megatron.spec")
    attn = _load("atomrl.lumen.models.glm53.megatron.attention")
    with open(cfg_path) as f:
        hf = json.load(f)
    cfg = spec_mod.glm53_transformer_config(hf)
    block = spec_mod.build_glm53_transformer_block_spec(cfg, pp_rank=0)
    assert len(block.layer_specs) == hf["num_hidden_layers"]
    for i, ls in enumerate(block.layer_specs):
        assert ls.submodules.self_attention.module is attn.GlmMoeDsaAttention
        mlp = ls.submodules.mlp.module.__name__
        assert mlp == ("MoELayer" if hf["mlp_layer_types"][i] == "sparse" else "MLP")
    assert cfg.glm53_indexer_types == hf["indexer_types"]
    assert cfg.moe_router_score_function == "sigmoid"
    assert (
        cfg.moe_router_enable_expert_bias and cfg.moe_router_topk_scaling_factor == 2.5
    )
