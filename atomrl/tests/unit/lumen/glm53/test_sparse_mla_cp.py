# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Multi-GPU test: context-parallel sparse MLA vs the single-rank fp32 reference.

Needs >= 4 GPUs; launches ``torchrun`` on the first 4 visible devices.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

CP = 4


@pytest.mark.multigpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < CP,
    reason=f"needs {CP} GPUs",
)
def test_cp4_sparse_mla_matches_single_rank_reference():
    worker = Path(__file__).with_name("_cp_sparse_worker.py")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={CP}",
            str(worker),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out[-4000:]
    assert "CP_SPARSE PASS" in out, out[-4000:]
