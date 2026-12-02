# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GLM-5.3 Megatron transformer-block spec and config (Lumen, no TE).

Attention is :class:`GlmMoeDsaAttention`; dense MLP / MoE / norms come from the
Lumen backend provider.  The block is built through Megatron's experimental
attention-variant builder (which already mixes dense and MoE layers via
``moe_layer_freq``) with the ``dsa`` variant hooked to the GLM attention, the
same mechanism the DSV4 spec uses.

    --spec atomrl.lumen.models.glm53.megatron.spec get_glm53_spec
"""

from __future__ import annotations

import json
from typing import Any

import torch

from atomrl.lumen.models.dsv4.megatron.spec_provider import LumenDSV4SpecProvider
from atomrl.lumen.models.glm53.megatron.attention import glm53_attention_module_spec


class LumenGlm53SpecProvider(LumenDSV4SpecProvider):
    """Lumen MoE/dense/norm backend (BF16 tuned GEMMs, Lumen grouped GEMM).

    Norm and linear stay separate modules: the GLM block norms are built as
    ``input_layernorm`` / ``pre_mlp_layernorm`` (HF key parity), not fused into
    ``LumenLayerNormLinear``.
    """

    def fuse_layernorm_and_linear(self):
        return False

    def column_parallel_layer_norm_linear(self):
        return None


def load_hf_config(path_or_dict: str | dict) -> dict[str, Any]:
    if isinstance(path_or_dict, dict):
        return path_or_dict
    with open(path_or_dict) as f:
        return json.load(f)


def glm53_transformer_config(hf: str | dict, **overrides):
    """Build an ``MLATransformerConfig`` for GLM-5.3 from its HF ``config.json``.

    ``overrides`` replace any derived field (e.g. ``num_layers``,
    ``tensor_model_parallel_size``).  GLM-specific runtime knobs that have no
    Megatron field are attached as plain attributes:
    ``glm53_indexer_types``, ``glm53_sparse_backend``, ``glm53_freeze_indexer``.
    """
    from megatron.core.transformer.transformer_config import MLATransformerConfig

    c = load_hf_config(hf)
    n_layers = overrides.pop("num_layers", c["num_hidden_layers"])
    mlp_types = c["mlp_layer_types"][:n_layers]
    indexer_types = list(c["indexer_types"][:n_layers])
    rope_theta = c["rope_parameters"]["rope_theta"]

    kwargs: dict[str, Any] = {
        "num_layers": n_layers,
        "hidden_size": c["hidden_size"],
        "ffn_hidden_size": c["intermediate_size"],
        "num_attention_heads": c["num_attention_heads"],
        "num_query_groups": c["num_attention_heads"],
        "kv_channels": c["qk_nope_head_dim"] + c["qk_rope_head_dim"],
        # MLA
        "multi_latent_attention": True,
        "q_lora_rank": c["q_lora_rank"],
        "kv_lora_rank": c["kv_lora_rank"],
        "qk_head_dim": c["qk_nope_head_dim"],
        "qk_pos_emb_head_dim": c["qk_rope_head_dim"],
        "v_head_dim": c["v_head_dim"],
        "rope_type": "rope",
        "rotary_base": rope_theta,
        "apply_rope_fusion": False,
        # DSA (variant name reused; the spec hooks in the GLM attention)
        "experimental_attention_variant": "dsa",
        "dsa_indexer_n_heads": c["index_n_heads"],
        "dsa_indexer_head_dim": c["index_head_dim"],
        "dsa_indexer_topk": c["index_topk"],
        "dsa_indexer_loss_coeff": 0.0,
        # norms / activation
        "normalization": "RMSNorm",
        "layernorm_epsilon": c["rms_norm_eps"],
        "gated_linear_unit": True,
        "activation_func": torch.nn.functional.silu,
        "add_bias_linear": False,
        "add_qkv_bias": False,
        "attention_dropout": 0.0,
        "hidden_dropout": 0.0,
        # MoE (layers whose mlp_layer_types == "sparse")
        "num_moe_experts": c["n_routed_experts"],
        "moe_layer_freq": [1 if t == "sparse" else 0 for t in mlp_types],
        "moe_ffn_hidden_size": c["moe_intermediate_size"],
        "moe_shared_expert_intermediate_size": (
            c["moe_intermediate_size"] * c["n_shared_experts"]
        ),
        "moe_router_topk": c["num_experts_per_tok"],
        "moe_router_score_function": "sigmoid",
        "moe_router_enable_expert_bias": True,
        "moe_router_topk_scaling_factor": c["routed_scaling_factor"],
        "moe_router_dtype": "fp32",
        "moe_router_load_balancing_type": "none",
        "moe_grouped_gemm": True,
        "moe_token_dispatcher_type": "alltoall",
        "moe_aux_loss_coeff": 0.0,
        # precision / init
        "bf16": True,
        "params_dtype": torch.bfloat16,
        "init_method_std": c["initializer_range"],
        "transformer_impl": "local",
    }
    cp_layout = overrides.pop("glm53_cp_layout", "zigzag")
    # Megatron's __post_init__ rejects CP for variant "dsa" (it guards the stock
    # DSAttention).  Our GLM attention/indexer implement CP themselves, so build the
    # config with cp=1 and set the real size afterwards.
    cp_size = overrides.pop("context_parallel_size", 1)
    kwargs.update(overrides)
    config = MLATransformerConfig(**kwargs)
    config.context_parallel_size = cp_size
    config.glm53_cp_layout = (
        cp_layout  # "zigzag" (Megatron CP batch slicing) | "contiguous"
    )
    config.glm53_indexer_types = indexer_types
    config.glm53_sparse_backend = "triton"
    config.glm53_freeze_indexer = True
    config.vocab_size = c["vocab_size"]
    return config


def build_glm53_transformer_block_spec(config, vp_stage=None, pp_rank=None):
    """TransformerBlockSubmodules for GLM-5.3 (temporary EAV builder hooks)."""
    from megatron.core.models.gpt import (
        experimental_attention_variant_module_specs as eav,
    )

    # Same non-TE Megatron shims DSV4 needs (MoE router GEMM, optimizer, JIT).
    from atomrl.lumen.models.dsv4.megatron.deepseek_v4 import (
        patch_dsv4_megatron_bootstrap,
    )

    patch_dsv4_megatron_bootstrap()

    orig_get_spec = eav.get_experimental_attention_variant_module_spec
    orig_get_backend = eav._get_backend_spec_provider

    def _patched_get_spec(config, backend=None):
        if config.experimental_attention_variant == "dsa":
            return glm53_attention_module_spec(config, backend)
        return orig_get_spec(config, backend)

    eav.get_experimental_attention_variant_module_spec = _patched_get_spec
    eav._get_backend_spec_provider = lambda config: LumenGlm53SpecProvider()
    try:
        return eav.get_transformer_block_with_experimental_attention_variant_spec(
            config, vp_stage=vp_stage, pp_rank=pp_rank
        )
    finally:
        eav.get_experimental_attention_variant_module_spec = orig_get_spec
        eav._get_backend_spec_provider = orig_get_backend


def get_glm53_spec(args, config, vp_stage):
    """Megatron ``--spec`` hook."""
    del args
    return build_glm53_transformer_block_spec(config, vp_stage)
