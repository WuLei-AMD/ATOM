# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSA lightning-indexer top-k: torch reference and the AITER fused backend.

Score (HF ``GlmMoeDsaIndexer``, see ``models/glm53/megatron/indexer.py``)::

    score[s, t] = sum_h w[s, h] * relu(q[s, h] . k[t] * D**-0.5)     (t <= s)

``w`` already carries the ``H**-0.5`` factor.  Since ``relu`` is positively
homogeneous, the ``D**-0.5`` factor can be folded into ``w``:
``score = sum_h (w * D**-0.5)[s, h] * relu(q[s, h] . k[t])``.  That is the form
AITER's ``mqa_topk_bf16`` computes (``relu=True``), so the fused path takes
``fold_softmax_scale(w, D)``.

Causality uses key-row windows ``[0, min(pos + 1, T))``, which requires keys in
natural global order (true for the non-CP path and for the CP path after
``gather_seq_natural``).

``indexer_topk`` returns ``[S, min(topk, T)]`` int32 with ``-1`` for masked slots,
in score order (descending).  The AITER backend returns the same set but in
ascending key order, and ties go to the smaller key index.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

BACKENDS = ("torch", "aiter")

# fp32 elements allowed for one [chunk, H, T] score tile.
_SCORE_TILE_ELEMS = 1 << 29

# AITER's kernel is bounded to 2^24 keys (see mqa_topk_bf16_config docs).
_AITER_MAX_KEYS = 1 << 24

_aiter_workspace: dict[int, torch.Tensor] = {}


def validate_backend(name: str) -> str:
    if name not in BACKENDS:
        raise ValueError(
            f"glm53 indexer top-k backend must be one of {BACKENDS}, got {name!r}"
        )
    return name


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
    """Chunked top-k of the lightning-indexer score (torch reference).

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


def fold_softmax_scale(w: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Fold ``D**-0.5`` into the head weights (exact: relu is positively homogeneous)."""
    return (w.float() * (head_dim**-0.5)).contiguous()


def causal_windows(
    q_positions: torch.Tensor, n_keys: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Key-row windows ``[0, min(pos + 1, n_keys))`` for causal queries over natural-order keys."""
    starts = torch.zeros(
        q_positions.shape, dtype=torch.int32, device=q_positions.device
    )
    ends = (q_positions.to(torch.int64) + 1).clamp(max=n_keys).to(torch.int32)
    return starts, ends


@torch.no_grad()
def reference_mqa_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    w_eff: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """fp32 torch model of ``mqa_topk_bf16``'s documented semantics (CPU-testable).

    Returns ``[rows, min(topk, T)]`` int32: each row's window keys, top by
    (score desc, index asc), then sorted ascending with ``-1`` padding.
    """
    t = k.shape[0]
    kk = min(topk, t)
    dot = torch.einsum("rhd,td->rht", q.float(), k.float()).clamp_min(0)
    scores = torch.einsum("rh,rht->rt", w_eff.float(), dot)
    cols = torch.arange(t, device=q.device)[None, :]
    in_window = (cols >= starts[:, None].long()) & (cols < ends[:, None].long())
    scores = scores.masked_fill(~in_window, float("-inf"))
    # stable sort on -score keeps the smaller index first among equal scores
    order = torch.sort(-scores, dim=-1, stable=True).indices[:, :kk]
    picked_ok = torch.gather(in_window, 1, order)
    picked = torch.where(picked_ok, order, torch.full_like(order, t))
    picked = torch.sort(picked, dim=-1).values
    return torch.where(picked == t, torch.full_like(picked, -1), picked).to(torch.int32)


def _workspace(cfg) -> torch.Tensor:
    """One workspace per device, grown to the largest configuration seen (shared by all layers)."""
    key = cfg.device.index
    ws = _aiter_workspace.get(key)
    if ws is None or ws.numel() < cfg.workspace_bytes:
        ws = cfg.workspace()
        _aiter_workspace[key] = ws
    return ws


def aiter_mqa_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    w_eff: torch.Tensor,
    topk: int,
    q_positions: torch.Tensor,
) -> torch.Tensor:
    """Fused top-k with AITER ``mqa_topk_bf16`` (gfx950, GPU only).

    q ``[S, H, D]`` bf16, k ``[T, D]`` bf16 in natural order, w_eff ``[S, H]`` fp32 with
    the softmax scale folded in (:func:`fold_softmax_scale`).  Returns ``[S, min(topk, T)]``
    int32, ``-1`` padded.  Raises ``RuntimeError`` if AITER is unavailable: no fallback.
    """
    try:
        from aiter.ops.opus.mqa_topk_bf16 import mqa_topk_bf16, mqa_topk_bf16_config
    except ImportError as exc:  # no silent fallback: the caller asked for aiter
        raise RuntimeError(
            "glm53 indexer top-k backend 'aiter' requested, but "
            "aiter.ops.opus.mqa_topk_bf16 is not importable"
        ) from exc
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
        raise ValueError(f"aiter top-k needs bf16 q/k, got {q.dtype} / {k.dtype}")
    t = k.shape[0]
    if t > _AITER_MAX_KEYS:
        raise ValueError(f"aiter top-k supports < 2^24 keys, got {t}")
    cfg = mqa_topk_bf16_config(
        q.device, max_rows=q.shape[0], max_keys=t, topk=topk, relu=True
    )
    starts, ends = causal_windows(q_positions, t)
    indices, _ = mqa_topk_bf16(
        q.contiguous(),
        k.contiguous(),
        w_eff.float().contiguous(),
        starts,
        ends,
        cfg=cfg,
        workspace=_workspace(cfg),
    )
    return indices
