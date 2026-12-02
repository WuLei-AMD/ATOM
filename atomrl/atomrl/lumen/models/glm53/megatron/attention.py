# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GLM-5.3 (glm_moe_dsa) absorbed-MLA + DSA attention with Lumen linears.

Math is the HF ``GlmMoeDsaAttention`` reference, evaluated in the absorbed
form so the sparse core works on the shared 576/512 latent instead of 64
expanded 256-wide heads:

    q_c  = RMSNorm_1e-6(q_down(x));   q = q_up(q_c) -> [H, 192 nope | 64 rope]
    kv   = kv_down(x) -> [512 latent | 64 rope];  latent = RMSNorm_1e-6(latent)
    q_nope' = q_nope @ W_UK[h]            (512)      W_kv_up[h] = [W_UK(192) ; W_UV(256)]
    P = softmax_{topk}(256**-0.5 * (q_nope'.latent + q_rope.k_rope))
    o_h = (P @ latent) @ W_UV[h]^T        (256);  out = proj(concat_h o_h)

``linear_kv_up_proj.weight`` stays one ``[H*448, 512]`` parameter (checkpoint
compatible); the absorption einsums read views of it, so autograd produces its
gradient exactly as in the unabsorbed model.
"""

from __future__ import annotations

import copy

import torch
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec

from atomrl.lumen.kernels.glm53.sparse_mla import sparse_mla_576_512
from atomrl.lumen.kernels.glm53.sparse_mla_cp import sparse_mla_576_512_cp
from atomrl.lumen.models.dsv4.megatron.deepseek_v4 import _allreduce_kv_grad_fp32
from atomrl.lumen.models.dsv4.megatron.layers import (
    LumenColumnParallelLinear,
    LumenDuplicatedLinear,
    LumenNorm,
    LumenRowParallelLinear,
)
from atomrl.lumen.models.glm53.megatron.index_share import (
    INDEX_SHARE,
    indexer_source_layers,
)
from atomrl.lumen.models.glm53.megatron.indexer import GlmDSAIndexer
from atomrl.lumen.ops.glm53.cp import cp_local_positions
from atomrl.lumen.ops.glm53.rope import apply_interleaved_rope, interleaved_rope_cos_sin

# HF GlmMoeDsaRMSNorm default eps for q_a_layernorm / kv_a_layernorm
# (the block norms use config.rms_norm_eps = 1e-5 instead).
_LATENT_NORM_EPS = 1e-6


class GlmMoeDsaAttention(MegatronModule):
    def __init__(
        self,
        config,
        submodules=None,
        layer_number: int = 1,
        attn_mask_type=None,
        attention_type: str | None = None,
        cp_comm_type: str | None = None,
        pg_collection=None,
    ):
        super().__init__(config=config)
        del submodules, attn_mask_type, attention_type, cp_comm_type

        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=["tp", "cp"]
            )
        self.pg_collection = pg_collection
        self.tp_group = pg_collection.tp
        # context parallelism: queries/KV rows are sharded along the sequence; the
        # sparse core gathers the whole KV (see kernels.glm53.sparse_mla_cp)
        self.cp_group = getattr(pg_collection, "cp", None)
        self.cp_size = self.cp_group.size() if self.cp_group is not None else 1
        self.cp_layout = getattr(config, "glm53_cp_layout", "zigzag")

        self.layer_id = layer_number - 1
        self.hidden = config.hidden_size
        self.n_heads = config.num_attention_heads
        tp = config.tensor_model_parallel_size
        assert self.n_heads % tp == 0
        self.n_local_heads = self.n_heads // tp
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.nope_dim = config.qk_head_dim
        self.rope_dim = config.qk_pos_emb_head_dim
        self.v_dim = config.v_head_dim
        self.q_head_dim = self.nope_dim + self.rope_dim
        self.rope_theta = config.rotary_base
        self.softmax_scale = self.q_head_dim**-0.5
        self.sequence_parallel = config.sequence_parallel
        self.backend = getattr(config, "glm53_sparse_backend", "triton")
        # debug: run absorption + sparse core in fp32 inside a bf16 layer (bisects
        # whether a bf16 gap comes from the core's roundings or from the linears)
        self.fp32_core = bool(getattr(config, "glm53_fp32_core", False))

        indexer_types = list(config.glm53_indexer_types)
        self.is_full_indexer_layer = indexer_types[self.layer_id] == "full"
        self.index_source = indexer_source_layers(indexer_types)[self.layer_id]

        config_no_sp = copy.copy(config)
        config_no_sp.sequence_parallel = False

        def dup(i, o):
            m = LumenDuplicatedLinear(
                i,
                o,
                config=config,
                init_method=config.init_method,
                bias=False,
                skip_bias_add=False,
                skip_weight_param_allocation=False,
                parallel_mode="duplicated",
            )
            m.weight.sequence_parallel = False
            return m

        def col(i, o):
            return LumenColumnParallelLinear(
                i,
                o,
                config=config_no_sp,
                init_method=config.init_method,
                bias=False,
                gather_output=False,
                skip_bias_add=False,
                is_expert=False,
                tp_group=self.tp_group,
            )

        self.linear_q_down_proj = dup(self.hidden, self.q_lora_rank)
        self.q_layernorm = LumenNorm(
            config_no_sp, self.q_lora_rank, eps=_LATENT_NORM_EPS
        )
        self.linear_q_up_proj = col(self.q_lora_rank, self.n_heads * self.q_head_dim)
        self.linear_kv_down_proj = dup(self.hidden, self.kv_lora_rank + self.rope_dim)
        self.kv_layernorm = LumenNorm(
            config_no_sp, self.kv_lora_rank, eps=_LATENT_NORM_EPS
        )
        self.linear_kv_up_proj = col(
            self.kv_lora_rank, self.n_heads * (self.nope_dim + self.v_dim)
        )
        self.linear_proj = LumenRowParallelLinear(
            self.n_heads * self.v_dim,
            self.hidden,
            config=config_no_sp,
            init_method=config.output_layer_init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )
        self.indexer = (
            GlmDSAIndexer(config, self.layer_id, pg_collection)
            if self.is_full_indexer_layer
            else None
        )

    # ------------------------------------------------------------------ topk
    def _select_topk(self, x: torch.Tensor, q_c: torch.Tensor) -> torch.Tensor:
        """Return ``[B, S, K]`` int32 selection for this layer's source layer."""
        if not self.is_full_indexer_layer:
            return INDEX_SHARE.get(self.index_source)
        topk = INDEX_SHARE.forced(self.layer_id)
        if topk is None:
            topk = self.indexer(x.detach(), q_c.detach())
        INDEX_SHARE.put(self.layer_id, topk)
        return topk

    # --------------------------------------------------------------- forward
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        **kwargs,
    ):
        if packed_seq_params is not None or inference_context is not None:
            raise NotImplementedError("GLM-5.3 attention: packed/inference unsupported")

        x = hidden_states
        if self.sequence_parallel:
            x = gather_from_sequence_parallel_region(
                x, tensor_parallel_output_grad=False, group=self.tp_group
            )
        s, b, _ = x.shape
        nh, rd = self.n_local_heads, self.rope_dim

        q_c = self.q_layernorm(self.linear_q_down_proj(x)[0])  # [s, b, q_lora]
        q = self.linear_q_up_proj(q_c)[0].view(s, b, nh, self.q_head_dim)
        q_nope, q_rope = q[..., : self.nope_dim], q[..., self.nope_dim :]

        kv = self.linear_kv_down_proj(x)[0]  # [s, b, 512 + 64]
        latent = self.kv_layernorm(kv[..., : self.kv_lora_rank])
        k_rope = kv[..., self.kv_lora_rank :]

        if self.cp_size > 1:  # global positions of this rank's tokens
            positions = cp_local_positions(
                s, self.cp_size, self.cp_group.rank(), self.cp_layout, x.device
            )
        else:
            positions = torch.arange(s, device=x.device)
        cos, sin = interleaved_rope_cos_sin(positions, rd, self.rope_theta)
        q_rope = apply_interleaved_rope(q_rope, cos, sin)
        k_rope = apply_interleaved_rope(k_rope, cos, sin)

        # absorption: W_kv_up local [nh * (nope + v), kv_lora] -> per-head views
        w = self.linear_kv_up_proj.weight.view(
            nh, self.nope_dim + self.v_dim, self.kv_lora_rank
        )
        w_uk, w_uv = w[:, : self.nope_dim], w[:, self.nope_dim :]
        if self.fp32_core:
            q_nope, q_rope, latent, k_rope = (
                t.float() for t in (q_nope, q_rope, latent, k_rope)
            )
            w_uk, w_uv = w_uk.float(), w_uv.float()
        q_abs = torch.einsum("sbhd,hdc->sbhc", q_nope, w_uk)
        q_full = torch.cat([q_abs, q_rope], dim=-1)  # [s, b, nh, 576]
        kv_full = torch.cat([latent, k_rope], dim=-1)  # [s, b, 576]
        kv_full = _allreduce_kv_grad_fp32(kv_full, self.tp_group)

        topk = self._select_topk(x, q_c)  # [b, s, K] natural global positions

        # flatten to the kernel's [N, H, D] layout (batch-major)
        q_flat = q_full.permute(1, 0, 2, 3).reshape(b * s, nh, -1)
        backend = "torch" if self.fp32_core else self.backend
        if self.cp_size > 1:
            o_lat = sparse_mla_576_512_cp(
                q_flat,
                kv_full.permute(1, 0, 2),  # [b, s_local, 576]
                topk,
                self.softmax_scale,
                self.cp_group,
                self.cp_layout,
                backend,
            )  # [b*s, nh, 512]
        else:
            kv_flat = kv_full.permute(1, 0, 2).reshape(b * s, -1)
            idx = topk
            if b > 1:
                off = (torch.arange(b, device=idx.device, dtype=idx.dtype) * s).view(
                    b, 1, 1
                )
                idx = torch.where(idx >= 0, idx + off, idx)
            o_lat = sparse_mla_576_512(
                q_flat, kv_flat, idx.reshape(b * s, -1), self.softmax_scale, backend
            )  # [b*s, nh, 512]
        o_lat = o_lat.view(b, s, nh, self.kv_lora_rank).permute(1, 0, 2, 3)
        o = torch.einsum("sbhc,hvc->sbhv", o_lat, w_uv)  # [s, b, nh, v]

        out, _ = self.linear_proj(o.reshape(s, b, nh * self.v_dim).to(x.dtype))
        if self.sequence_parallel:
            out = scatter_to_sequence_parallel_region(out, group=self.tp_group)
        return out, None


def glm53_attention_module_spec(config=None, backend=None) -> ModuleSpec:
    del config, backend
    return ModuleSpec(
        module=GlmMoeDsaAttention,
        submodules=None,
        metainfo={"fuse_input_layernorm": False},
    )
