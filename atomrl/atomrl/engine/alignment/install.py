# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Process-level entry point for the ATOM-side alignment patches."""

from __future__ import annotations

import logging
import os

from atomrl.engine.alignment import decode_align, stable_gemm

logger = logging.getLogger("atomrl.alignment")


def install_rollout_alignment() -> None:
    """Install the alignment patches this process needs.

    Decode attention and the scheduler hooks are always installed when this
    entry point runs, because the replica manager only adds the startup
    directory for consistency runs. The GEMM padding follows
    ``ATOMRL_STABLE_GEMM``.
    """
    decode_align.install()
    if os.environ.get("ATOMRL_STABLE_GEMM", "0") == "1":
        stable_gemm.install()
        logger.info("stable GEMM padding enabled (ATOMRL_STABLE_GEMM=1)")
