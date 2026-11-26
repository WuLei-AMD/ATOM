# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Pad ATOM's BF16 ``TunedGemm.mm`` onto splitK=1 buckets.

Training and rollout must reduce a row the same way. Some ``(M, N, K)`` shapes
resolve to a tuned row with splitK > 1, whose atomic BF16 reduction is not
deterministic. :func:`call_stable_tgemm_mm` pads M to a stable bucket, which
leaves every original row unchanged. ATOM calls ``TunedGemm.mm`` directly, so
this module wraps that method.
"""

from __future__ import annotations

import logging
from types import ModuleType

from atomrl.engine.alignment.import_hooks import after_import
from atomrl.lumen.ops.gemm.stable_tgemm_mm import call_stable_tgemm_mm

logger = logging.getLogger("atomrl.alignment.stable_gemm")

_MARK = "_atomrl_stable_tgemm"


def install() -> None:
    """Wrap ``aiter.tuned_gemm.TunedGemm.mm`` once aiter has loaded it."""
    after_import("aiter.tuned_gemm", _patch_tuned_gemm)


def _patch_tuned_gemm(module: ModuleType) -> None:
    """Replace ``TunedGemm.mm`` with the padded version, once per class."""
    orig_mm = module.TunedGemm.mm
    if getattr(orig_mm, _MARK, False):
        return

    def _mm(self, inp, weight, bias=None, otype=None):
        return call_stable_tgemm_mm(orig_mm, self, inp, weight, bias, otype)

    setattr(_mm, _MARK, True)
    module.TunedGemm.mm = _mm
    logger.info("installed stable splitK=1 padding on aiter TunedGemm.mm")
