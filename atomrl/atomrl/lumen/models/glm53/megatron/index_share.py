# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Cross-layer DSA top-k sharing (IndexShare) for GLM-5.3.

``indexer_types[i] == "full"`` layers run their own indexer; ``"shared"``
layers reuse the selection of the closest preceding full layer.  Megatron's
``TransformerLayer`` has no side channel between layers, so selections travel
through this process-local store keyed by the *source layer id*.  Keying by
layer (instead of "the last written tensor") keeps activation recomputation
correct: the recomputed forward of a shared layer still reads the tensor its
own full layer produced in the original forward.

Limitations (documented, asserted where possible):
  * a shared layer must be on the same pipeline stage as its source layer;
  * one microbatch in flight per process (pipeline schedules that interleave
    microbatches on one rank would need the store keyed by microbatch too).
"""

from __future__ import annotations

import torch


def indexer_source_layers(indexer_types: list[str]) -> list[int]:
    """``source[i]`` = layer whose top-k layer ``i`` uses (itself if full)."""
    sources: list[int] = []
    last_full = None
    for i, kind in enumerate(indexer_types):
        if kind == "full":
            last_full = i
            sources.append(i)
        elif kind == "shared":
            if last_full is None:
                raise ValueError(
                    f"layer {i} is 'shared' but no earlier 'full' indexer layer exists"
                )
            sources.append(last_full)
        else:
            raise ValueError(f"unknown indexer type {kind!r} at layer {i}")
    return sources


class IndexShareState:
    """Per-process store of top-k selections, keyed by source layer id."""

    def __init__(self) -> None:
        self._topk: dict[int, torch.Tensor] = {}
        self._forced: dict[int, torch.Tensor] = {}

    def put(self, layer_id: int, topk: torch.Tensor) -> None:
        self._topk[layer_id] = topk

    def get(self, layer_id: int) -> torch.Tensor:
        try:
            return self._topk[layer_id]
        except KeyError:
            raise RuntimeError(
                f"no top-k stored for source layer {layer_id}; a shared layer ran "
                "before its full-indexer layer (different pipeline stage?)"
            ) from None

    def force(self, layer_id: int, topk: torch.Tensor) -> None:
        """Replay a fixed selection for a full layer (tests, rollout replay)."""
        self._forced[layer_id] = topk

    def forced(self, layer_id: int) -> torch.Tensor | None:
        return self._forced.get(layer_id)

    def clear(self) -> None:
        self._topk.clear()
        self._forced.clear()


INDEX_SHARE = IndexShareState()
