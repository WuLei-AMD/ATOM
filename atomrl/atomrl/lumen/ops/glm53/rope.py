# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Interleaved RoPE used by GLM-5.3 MLA and its DSA indexer.

The checkpoint stores rotary dims as interleaved pairs ``(x0, x1), (x2, x3), ...``
each rotated by one frequency. Like the HF reference
(``apply_rotary_pos_emb_interleave``) the result is laid out as
``[x_even * cos - x_odd * sin, x_odd * cos + x_even * sin]`` (concatenated
halves).  The same permutation is applied to q and k, so q.k is unchanged, and
the permutation is absorbed consistently into the following projections.

Math runs in fp32; the result is cast back to the input dtype.
"""

from __future__ import annotations

import torch

_INV_FREQ_CACHE: dict[tuple[int, float, str], torch.Tensor] = {}


def _inv_freq(dim: int, theta: float, device: torch.device) -> torch.Tensor:
    key = (dim, float(theta), str(device))
    inv = _INV_FREQ_CACHE.get(key)
    if inv is None:
        inv = 1.0 / (
            float(theta)
            ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        )
        _INV_FREQ_CACHE[key] = inv
    return inv


def interleaved_rope_cos_sin(
    positions: torch.Tensor, dim: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fp32 ``cos, sin`` of shape ``[len(positions), dim // 2]``."""
    inv = _inv_freq(dim, theta, positions.device)
    freqs = positions.to(torch.float32)[:, None] * inv[None, :]
    return freqs.cos(), freqs.sin()


def apply_interleaved_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate ``x[S, ..., D]`` with ``cos/sin[S, D // 2]`` (differentiable)."""
    s, d = x.shape[0], x.shape[-1]
    assert cos.shape == (s, d // 2), (cos.shape, x.shape)
    view = (s,) + (1,) * (x.dim() - 2) + (d // 2,)
    c = cos.view(view)
    sn = sin.view(view)
    xf = x.float()
    x1 = xf[..., 0::2]
    x2 = xf[..., 1::2]
    out = torch.cat([x1 * c - x2 * sn, x2 * c + x1 * sn], dim=-1)
    return out.to(x.dtype)
