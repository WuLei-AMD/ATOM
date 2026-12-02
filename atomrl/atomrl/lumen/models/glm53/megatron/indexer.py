# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GLM-5.3 DSA lightning indexer (Lumen linears, no Transformer Engine).

Matches HF ``GlmMoeDsaIndexer``:

    q = wq_b(q_resid) -> [S, H, 128]; first 64 dims get interleaved RoPE
    k = LayerNorm(wk(x)) -> [S, 128];  first 64 dims get interleaved RoPE
    w = weights_proj(x).float() * H**-0.5
    score[s, t] = sum_h w[s, h] * relu(q[s, h] . k[t] * 128**-0.5)   (t <= s)
    topk(score, 2048); masked (-inf) slots are returned as -1

The selection is non-differentiable.  Parameters are frozen by default
(``config.glm53_freeze_indexer``), matching the frozen-topk SFT recipe.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from megatron.core.transformer.module import MegatronModule
from torch import nn

from atomrl.lumen.models.dsv4.megatron.layers import LumenDuplicatedLinear
from atomrl.lumen.ops.glm53.cp import cp_local_positions, gather_seq_natural
from atomrl.lumen.ops.glm53.rope import apply_interleaved_rope, interleaved_rope_cos_sin

# fp32 elements allowed for one [chunk, H, T] score tile.
_SCORE_TILE_ELEMS = 1 << 29


class _BiasLayerNorm(nn.Module):
    """LayerNorm with weight+bias (HF ``k_norm``)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)


def _dot_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` with fp32 output; bf16 inputs accumulate in fp32."""
    if a.dtype == torch.float32:
        return a @ b
    try:
        return torch.mm(a, b, out_dtype=torch.float32)
    except (TypeError, RuntimeError):
        return a.float() @ b.float()


@torch.no_grad()
def indexer_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    topk: int,
    q_positions: torch.Tensor,
    k_positions: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Chunked top-k of the lightning-indexer score.

    q ``[S, H, D]``, k ``[T, D]``, w ``[S, H]`` (fp32, already ``H**-0.5``-scaled).
    Returns ``[S, min(topk, T)]`` int32 absolute key rows, ``-1`` where masked.
    """
    s, h, d = q.shape
    t = k.shape[0]
    kk = min(topk, t)
    out = torch.empty(s, kk, dtype=torch.int32, device=q.device)
    chunk = max(16, min(s, _SCORE_TILE_ELEMS // (h * t)))
    k_t = k.t().contiguous()
    for s0 in range(0, s, chunk):
        s1 = min(s0 + chunk, s)
        c = s1 - s0
        dot = _dot_fp32(q[s0:s1].reshape(c * h, d), k_t)  # [c*H, T] fp32
        dot = F.relu_(dot.mul_(softmax_scale)).view(c, h, t)
        scores = torch.bmm(w[s0:s1].unsqueeze(1), dot).squeeze(1)  # [c, T]
        causal = k_positions[None, :] > q_positions[s0:s1, None]
        scores.masked_fill_(causal, float("-inf"))
        val, idx = scores.topk(kk, dim=-1)
        out[s0:s1] = idx.to(torch.int32).masked_fill_(val == float("-inf"), -1)
    return out


class GlmDSAIndexer(MegatronModule):
    def __init__(self, config, layer_id: int, pg_collection=None):
        super().__init__(config=config)
        # context parallelism: local queries, keys gathered over the CP group
        self.cp_group = getattr(pg_collection, "cp", None)
        self.cp_size = self.cp_group.size() if self.cp_group is not None else 1
        self.cp_layout = getattr(config, "glm53_cp_layout", "zigzag")
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.q_lora_rank = config.q_lora_rank
        self.n_heads = config.dsa_indexer_n_heads
        self.head_dim = config.dsa_indexer_head_dim
        self.topk = config.dsa_indexer_topk
        self.rope_dim = config.qk_pos_emb_head_dim
        self.rope_theta = config.rotary_base
        self.softmax_scale = self.head_dim**-0.5

        def lin(i, o):
            return LumenDuplicatedLinear(
                i,
                o,
                config=config,
                init_method=config.init_method,
                bias=False,
                skip_bias_add=False,
                skip_weight_param_allocation=False,
                parallel_mode="duplicated",
            )

        self.linear_wq_b = lin(self.q_lora_rank, self.n_heads * self.head_dim)
        self.linear_wk = lin(self.hidden_size, self.head_dim)
        self.k_norm = _BiasLayerNorm(self.head_dim, eps=1e-6, dtype=config.params_dtype)
        self.linear_weights_proj = lin(self.hidden_size, self.n_heads)

        for p in self.parameters():
            p.sequence_parallel = False
        if getattr(config, "glm53_freeze_indexer", True):
            for p in self.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, qr: torch.Tensor) -> torch.Tensor:
        """x ``[s, B, hidden]``, qr ``[s, B, q_lora]`` -> ``[B, s, topk]`` int32.

        ``s`` is the CP-local length; returned indices are natural *global*
        positions (keys are gathered over the CP group into natural order).
        """
        s, b, _ = x.shape
        cp = self.cp_size
        if cp > 1:
            positions = cp_local_positions(
                s, cp, self.cp_group.rank(), self.cp_layout, x.device
            )
        else:
            positions = torch.arange(s, device=x.device)
        cos, sin = interleaved_rope_cos_sin(positions, self.rope_dim, self.rope_theta)

        q = self.linear_wq_b(qr)[0].view(s, b, self.n_heads, self.head_dim)
        k = self.k_norm(self.linear_wk(x)[0])  # [s, B, D]
        rd = self.rope_dim
        q = torch.cat([apply_interleaved_rope(q[..., :rd], cos, sin), q[..., rd:]], -1)
        k = torch.cat([apply_interleaved_rope(k[..., :rd], cos, sin), k[..., rd:]], -1)
        w = self.linear_weights_proj(x)[0].float() * (self.n_heads**-0.5)

        if cp > 1:
            k = gather_seq_natural(k, 0, self.cp_group, self.cp_layout)  # [S, B, D]
            k_positions = torch.arange(s * cp, device=x.device)
        else:
            k_positions = positions

        out = []
        for i in range(b):
            out.append(
                indexer_topk(
                    q[:, i].contiguous(),
                    k[:, i].contiguous(),
                    w[:, i].contiguous(),
                    self.topk,
                    positions,
                    k_positions,
                    self.softmax_scale,
                )
            )
        return torch.stack(out, dim=0)
