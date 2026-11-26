# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""128x128 block FP8 weight quantization with ATOM's arithmetic.

ATOM's ``per_block_fp8`` online quant runs
``atom.quantization.quark.utils.quantize_weight_to_fp8_128x128_blockscale``.
Training must produce the same bytes and scales for its forward to match the
rollout, but training code does not import ATOM, so the same torch op sequence
is kept here. ``tests/atomrl/test_train_infer_consistency.py`` compares the two
bit for bit.
"""

from __future__ import annotations

import torch

BLOCK = 128


def quantize_weight_fp8_128x128(
    weight: torch.Tensor, quant_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight to FP8 with one FP32 scale per 128x128 block.

    Args:
        weight: ``(N, K)`` weight in any floating dtype.
        quant_dtype: FP8 dtype of the quantized weight.

    Returns:
        ``(q_weight, scale)``: the ``(N, K)`` FP8 weight and the
        ``(ceil(N/128), ceil(K/128))`` FP32 block scales.
    """
    if weight.dim() != 2:
        raise ValueError(f"expected 2D weight, got shape={tuple(weight.shape)}")

    w = weight.to(torch.float32).contiguous()
    n, k = w.shape
    n_blocks = (n + BLOCK - 1) // BLOCK
    k_blocks = (k + BLOCK - 1) // BLOCK
    n_padded = n_blocks * BLOCK
    k_padded = k_blocks * BLOCK
    if n_padded != n or k_padded != k:
        w = torch.nn.functional.pad(w, (0, k_padded - k, 0, n_padded - n))

    w_blocks = w.view(n_blocks, BLOCK, k_blocks, BLOCK).permute(0, 2, 1, 3).contiguous()
    finfo = torch.finfo(quant_dtype)
    block_amax = w_blocks.abs().amax(dim=(2, 3))
    scale = (block_amax / finfo.max).clamp_min(torch.finfo(torch.float32).tiny)
    q_blocks = torch.clamp(
        w_blocks / scale.unsqueeze(-1).unsqueeze(-1), min=finfo.min, max=finfo.max
    ).to(quant_dtype)
    q_weight = (
        q_blocks.permute(0, 2, 1, 3)
        .contiguous()
        .view(n_padded, k_padded)[:n, :k]
        .contiguous()
    )
    return q_weight, scale.to(torch.float32).contiguous()
