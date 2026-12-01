# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Per-layer HF <-> Megatron tensor mapping for the GLM-5.3 BF16 checkpoint.

Canonical "raw" names are the HF checkpoint names relative to
``model.layers.{i}.`` with experts unfused
(``mlp.experts.{e}.{gate,up,down}_proj.weight``).  Every mapper works on any
tensor kind (weights, gradients) so parity tests can map grads with the same
code that loads weights.
"""

from __future__ import annotations

import json
import os

import torch

# attention (raw name -> megatron name, relative to the TransformerLayer)
_ATTN = {
    "self_attn.q_a_proj.weight": "self_attention.linear_q_down_proj.weight",
    "self_attn.q_a_layernorm.weight": "self_attention.q_layernorm.weight",
    "self_attn.q_b_proj.weight": "self_attention.linear_q_up_proj.weight",
    "self_attn.kv_a_proj_with_mqa.weight": "self_attention.linear_kv_down_proj.weight",
    "self_attn.kv_a_layernorm.weight": "self_attention.kv_layernorm.weight",
    "self_attn.kv_b_proj.weight": "self_attention.linear_kv_up_proj.weight",
    "self_attn.o_proj.weight": "self_attention.linear_proj.weight",
}
_INDEXER = {
    "self_attn.indexer.wq_b.weight": "self_attention.indexer.linear_wq_b.weight",
    "self_attn.indexer.wk.weight": "self_attention.indexer.linear_wk.weight",
    "self_attn.indexer.k_norm.weight": "self_attention.indexer.k_norm.weight",
    "self_attn.indexer.k_norm.bias": "self_attention.indexer.k_norm.bias",
    "self_attn.indexer.weights_proj.weight": "self_attention.indexer.linear_weights_proj.weight",
}
_NORMS = {
    "input_layernorm.weight": "input_layernorm.weight",
    "post_attention_layernorm.weight": "pre_mlp_layernorm.weight",
}


class HFCheckpointReader:
    """Lazy per-tensor reader over a (cut) GLM-5.3 safetensors directory."""

    def __init__(self, ckpt_dir: str):
        from safetensors import safe_open

        self._safe_open = safe_open
        self.dir = ckpt_dir
        with open(os.path.join(ckpt_dir, "model.safetensors.index.json")) as f:
            self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        self._handles: dict[str, object] = {}

    def _handle(self, shard: str):
        h = self._handles.get(shard)
        if h is None:
            h = self._safe_open(os.path.join(self.dir, shard), "pt", device="cpu")
            self._handles[shard] = h
        return h

    def get(self, name: str, device="cpu") -> torch.Tensor:
        return self._handle(self.weight_map[name]).get_tensor(name).to(device)

    def rows(self, name: str, rows: torch.Tensor, device="cpu") -> torch.Tensor:
        """Gather rows of a 2-D tensor (e.g. embedding lookup) without a full load."""
        sl = self._handle(self.weight_map[name]).get_slice(name)
        out = [sl[int(r) : int(r) + 1] for r in rows.tolist()]
        return torch.cat(out, dim=0).to(device)

    def layer_names(self, layer: int) -> list[str]:
        p = f"model.layers.{layer}."
        return [n[len(p) :] for n in self.weight_map if n.startswith(p)]

    def read_layer(self, layer: int, device="cpu") -> dict[str, torch.Tensor]:
        p = f"model.layers.{layer}."
        return {n: self.get(p + n, device) for n in self.layer_names(layer)}


def _expert_ids(raw: dict[str, torch.Tensor]) -> list[int]:
    ids = {
        int(k.split(".")[2])
        for k in raw
        if k.startswith("mlp.experts.") and k.split(".")[2].isdigit()
    }
    return sorted(ids)


def raw_to_megatron(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map raw HF layer tensors to ``TransformerLayer`` parameter names."""
    out: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()

    def take(src: str, dst: str):
        out[dst] = raw[src]
        consumed.add(src)

    for table in (_ATTN, _INDEXER, _NORMS):
        for src, dst in table.items():
            if src in raw:
                take(src, dst)

    def cat_gate_up(prefix: str) -> torch.Tensor:
        g, u = f"{prefix}gate_proj.weight", f"{prefix}up_proj.weight"
        consumed.update((g, u))
        return torch.cat([raw[g], raw[u]], dim=0)  # gate first (HF chunk order)

    if "mlp.gate_proj.weight" in raw:  # dense
        out["mlp.linear_fc1.weight"] = cat_gate_up("mlp.")
        take("mlp.down_proj.weight", "mlp.linear_fc2.weight")
    else:  # MoE
        take("mlp.gate.weight", "mlp.router.weight")
        take("mlp.gate.e_score_correction_bias", "mlp.router.expert_bias")
        out["mlp.shared_experts.linear_fc1.weight"] = cat_gate_up("mlp.shared_experts.")
        take(
            "mlp.shared_experts.down_proj.weight",
            "mlp.shared_experts.linear_fc2.weight",
        )
        for e in _expert_ids(raw):
            out[f"mlp.experts.linear_fc1.weight{e}"] = cat_gate_up(f"mlp.experts.{e}.")
            take(
                f"mlp.experts.{e}.down_proj.weight",
                f"mlp.experts.linear_fc2.weight{e}",
            )

    leftover = set(raw) - consumed
    if leftover:
        raise KeyError(f"unmapped HF layer tensors: {sorted(leftover)[:5]} ...")
    return out


def megatron_to_raw(named: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Inverse of :func:`raw_to_megatron` (weights, grads; absent entries are fine)."""
    inv = {
        dst: src for table in (_ATTN, _INDEXER, _NORMS) for src, dst in table.items()
    }
    inv["mlp.router.weight"] = "mlp.gate.weight"
    inv["mlp.router.expert_bias"] = "mlp.gate.e_score_correction_bias"
    inv["mlp.linear_fc2.weight"] = "mlp.down_proj.weight"
    inv["mlp.shared_experts.linear_fc2.weight"] = "mlp.shared_experts.down_proj.weight"
    out: dict[str, torch.Tensor] = {}

    def split_gate_up(t: torch.Tensor, prefix: str) -> None:
        half = t.shape[0] // 2
        out[f"{prefix}gate_proj.weight"] = t[:half]
        out[f"{prefix}up_proj.weight"] = t[half:]

    for k, v in named.items():
        if k in inv:
            out[inv[k]] = v
        elif k == "mlp.linear_fc1.weight":
            split_gate_up(v, "mlp.")
        elif k == "mlp.shared_experts.linear_fc1.weight":
            split_gate_up(v, "mlp.shared_experts.")
        elif k.startswith("mlp.experts.linear_fc1.weight"):
            split_gate_up(v, f"mlp.experts.{k[len('mlp.experts.linear_fc1.weight'):]}.")
        elif k.startswith("mlp.experts.linear_fc2.weight"):
            e = k[len("mlp.experts.linear_fc2.weight") :]
            out[f"mlp.experts.{e}.down_proj.weight"] = v
        else:
            raise KeyError(f"no HF mapping for Megatron tensor {k!r}")
    return out


def load_megatron_layer(layer: torch.nn.Module, raw: dict[str, torch.Tensor]) -> None:
    """Copy raw HF tensors into a built ``TransformerLayer`` (strict)."""
    mapped = raw_to_megatron(raw)
    targets: dict[str, torch.Tensor] = {}
    for n, p in layer.named_parameters():
        targets[n] = p.data
    for n, b in layer.named_buffers():
        if not n.endswith("local_tokens_per_expert"):
            targets[n] = b
    missing = set(targets) - set(mapped)
    extra = set(mapped) - set(targets)
    if missing or extra:
        raise KeyError(
            f"layer/checkpoint mismatch: missing={sorted(missing)[:5]} "
            f"extra={sorted(extra)[:5]}"
        )
    with torch.no_grad():
        for n, t in targets.items():
            src = mapped[n]
            if tuple(src.shape) != tuple(t.shape):
                raise ValueError(
                    f"{n}: ckpt {tuple(src.shape)} vs param {tuple(t.shape)}"
                )
            t.copy_(src.to(device=t.device, dtype=t.dtype))
