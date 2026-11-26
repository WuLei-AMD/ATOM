# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Replace RMSNorm modules with the aiter ``rmsnorm2d_fwd`` ATOM inference runs.

The default (non-ATOM) norm patch is ``LumenConfig._patch_norms``.
"""

from __future__ import annotations

import logging
import os

from torch import nn

from atomrl.lumen.kernels.rmsnorm_autograd import rmsnorm_fns
from atomrl.lumen.ops.normalization.rmsnorm_with_residual import RMSNormWithResidual

logger = logging.getLogger(__name__)

ATOM_NORM_CLASSES = (
    "RMSNorm",
    "LlamaRMSNorm",
    "MistralRMSNorm",
    "Qwen2RMSNorm",
    "MegatronRMSNorm",
    "TENorm",
    "LumenRMSNorm",
    "_MegatronCompatibleTLNorm",
    "MegatronCompatibleTLNorm",
    "_MegatronCompatibleTLRMSNorm",
    "MegatronCompatibleTLRMSNorm",
)


def patch_atom_norms(model: nn.Module, *, extra_classes: tuple[str, ...] = ()) -> int:
    """Install :class:`RMSNormWithResidual` in place of every RMSNorm on *model*.

    ``Qwen3RMSNorm`` is replaced only when the caller names it in
    ``extra_classes`` (the ``rmsnorm`` atom_ops tag). ``ATOM_USE_TORCH_RMSNORM=1``
    keeps the original modules, matching an ATOM rollout on torch RMSNorm.

    Args:
        model: HF model to patch in place.
        extra_classes: Additional norm class names to replace.

    Returns:
        Number of norm modules replaced.
    """
    if os.environ.get("ATOM_USE_TORCH_RMSNORM", "0") == "1":
        logger.info("ATOM rollout: ATOM_USE_TORCH_RMSNORM=1, keeping original RMSNorm")
        return 0

    # Importing the kernels here, rather than on the first forward, keeps
    # a missing aiter install as a patch-time error.
    rmsnorm_fns()

    norm_classes = (*ATOM_NORM_CLASSES, *extra_classes)
    count = 0
    for _name, module in model.named_modules():
        for attr_name, child in list(module.named_children()):
            if type(child).__name__ not in norm_classes:
                continue
            w = getattr(child, "weight", None)
            if w is None:
                w = getattr(getattr(child, "_norm", None), "weight", None)
            if w is None:
                continue
            eps = getattr(
                child,
                "eps",
                getattr(child, "variance_epsilon", getattr(child, "epsilon", 1e-6)),
            )
            repl = RMSNormWithResidual(w, eps)
            if w.is_meta:
                repl.to(device="meta")
            setattr(module, attr_name, repl)
            count += 1
    if count:
        logger.info(
            "Replaced %d RMSNorm modules with ATOM-aligned aiter.rmsnorm2d_fwd", count
        )
    return count
