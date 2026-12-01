# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Unit tests for the GLM-5.3 22-layer cut tool (numerics + selection, no GPU)."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import numpy as np

_MOD_PATH = (
    pathlib.Path(__file__).resolve().parents[4]
    / "atomrl"
    / "lumen"
    / "models"
    / "glm53"
    / "checkpoint"
    / "cut_22layer.py"
)
_spec = importlib.util.spec_from_file_location("cut_22layer", _MOD_PATH)
cut = importlib.util.module_from_spec(_spec)
# Register before exec so dataclasses can resolve the module namespace.
sys.modules["cut_22layer"] = cut
_spec.loader.exec_module(cut)


def test_e4m3fn_lut_known_codes() -> None:
    lut = cut.LUT
    assert lut[0x00] == 0.0
    assert lut[0x80] == 0.0 and np.signbit(lut[0x80])  # negative zero
    assert lut[0x7E] == 448.0  # max finite E4M3FN
    assert lut[0xFE] == -448.0
    assert lut[0x01] == 2.0**-9  # smallest subnormal
    assert lut[0x08] == 2.0**-6  # smallest normal
    assert lut[0x38] == 1.0  # exponent 7, mantissa 0
    assert np.isnan(lut[0x7F]) and np.isnan(lut[0xFF])
    assert np.isfinite(np.delete(lut, [0x7F, 0xFF])).all()


def test_bf16_round_to_nearest_even() -> None:
    # Exact tie, lower bits 0x8000, upper 0x3F80 is even -> stays.
    assert (
        cut.f32_to_bf16_bits(np.array([np.uint32(0x3F808000).view(np.float32)]))[0]
        == 0x3F80
    )
    # Exact tie, upper 0x3F81 is odd -> rounds up to 0x3F82.
    assert (
        cut.f32_to_bf16_bits(np.array([np.uint32(0x3F818000).view(np.float32)]))[0]
        == 0x3F82
    )
    # Just above the tie rounds up.
    assert (
        cut.f32_to_bf16_bits(np.array([np.uint32(0x3F808001).view(np.float32)]))[0]
        == 0x3F81
    )


def test_dequant_partial_last_block() -> None:
    # 576 rows = 4 full 128-row blocks + one 64-row partial block -> 5 scale rows.
    w = np.full((576, 300), 0x38, dtype=np.uint8)  # all 1.0
    scale = np.ones((5, 3), dtype=np.float32)
    scale[4, :] = 2.0
    scale[:, 2] *= 3.0  # last column block: 300 = 2*128 + 44
    out = cut.dequant_fp8_block(w, scale)
    assert out.shape == (576, 300)
    assert out[0, 0] == 1.0
    assert out[511, 0] == 1.0  # last row of block 3
    assert out[520, 0] == 2.0  # first row of the partial block 4
    assert out[0, 299] == 3.0
    assert out[575, 299] == 6.0


def test_dequant_rejects_wrong_scale_shape() -> None:
    w = np.zeros((256, 256), dtype=np.uint8)
    try:
        cut.dequant_fp8_block(w, np.ones((1, 2), dtype=np.float32))
    except ValueError as e:
        assert "scale shape" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_layer_selection_and_scale_pairing() -> None:
    wm = {
        "model.embed_tokens.weight": "a",
        "model.layers.0.self_attn.q_a_proj.weight": "a",
        "model.layers.0.self_attn.q_a_proj.weight_scale_inv": "a",
        "model.layers.21.mlp.experts.255.up_proj.weight": "b",
        "model.layers.22.mlp.experts.0.up_proj.weight": "c",
        "model.layers.78.eh_proj.weight": "d",
        "lm_head.weight": "d",
    }
    kept = cut.kept_weight_names(wm)
    assert set(kept) == {
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_a_proj.weight",
        "model.layers.21.mlp.experts.255.up_proj.weight",
        "lm_head.weight",
    }
    assert cut.scale_name("model.layers.0.self_attn.q_a_proj.weight") == (
        "model.layers.0.self_attn.q_a_proj.weight_scale_inv"
    )


def test_safetensors_roundtrip(tmp_path: pathlib.Path) -> None:
    a = np.arange(12, dtype=np.uint16).reshape(3, 4)
    b = np.linspace(-1, 1, 5, dtype=np.float32)
    path = str(tmp_path / "x.safetensors")
    cut.write_safetensors(
        path,
        [
            ("a", "BF16", a.shape, a.tobytes()),
            ("b", "F32", b.shape, b.tobytes()),
        ],
    )
    cut.check_shard_integrity(path)
    base, header = cut.read_safetensors_header(path)
    assert header["a"]["dtype"] == "BF16" and header["a"]["shape"] == [3, 4]
    raw = np.memmap(path, mode="r", dtype=np.uint8)
    s, e = header["b"]["data_offsets"]
    np.testing.assert_array_equal(
        np.frombuffer(raw[base + s : base + e], dtype=np.float32), b
    )


def test_rewrite_config_truncates_layer_lists() -> None:
    cfg = {
        "num_hidden_layers": 78,
        "num_nextn_predict_layers": 1,
        "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 75,
        "indexer_types": ["full"] * 3 + ["shared"] * 75,
        "quantization_config": {"quant_method": "fp8"},
        "dtype": "bfloat16",
    }
    out = cut.rewrite_config(cfg)
    assert out["num_hidden_layers"] == 22
    assert out["num_nextn_predict_layers"] == 0
    assert len(out["mlp_layer_types"]) == 22 and len(out["indexer_types"]) == 22
    assert "quantization_config" not in out
    json.dumps(out)  # serializable
    assert cfg["num_hidden_layers"] == 78  # input not mutated
