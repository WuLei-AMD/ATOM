# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Train-inference alignment patches for the ATOM rollout engine.

The modules here patch ATOM and aiter at import time (decode attention, the
scheduler's retirement, o_proj quantization, the BF16 GEMM M-padding) so that
rollout logprobs match the training side bit for bit. They are injected into
the rollout worker processes only for consistency runs: the replica manager
puts ``startup/`` on PYTHONPATH when ``ATOMRL_CONSISTENT=1``.
"""
