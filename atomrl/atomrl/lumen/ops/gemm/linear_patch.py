# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Route ``nn.Linear`` forwards through ``TunedGemm.mm``, the entry ATOM inference uses.

The backward of each patched linear stays on torch matmul. The default
(non-ATOM) linear patch is ``LumenConfig._patch_linear``.
"""

from __future__ import annotations

import logging

from torch import nn

from atomrl.lumen.ops.gemm.linear_autograd import make_tuned_linear_fn
from atomrl.lumen.ops.gemm.stable_tgemm_mm import stable_tgemm_mm

logger = logging.getLogger(__name__)


def patch_atom_linear(model: nn.Module) -> int:
    """Replace every ``nn.Linear`` forward with an ATOM-matched ``TunedGemm.mm`` call.

    ``lm_head`` stays on the BF16 ``tgemm.mm`` even when ATOM per_block_fp8 is
    active, because ATOM keeps its LM head unquantized.

    Args:
        model: HF model to patch in place.

    Returns:
        Number of ``nn.Linear`` modules patched.
    """
    from aiter.tuned_gemm import TunedGemm

    tgemm = TunedGemm()
    linear_fn = make_tuned_linear_fn(tgemm)

    count = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):

            def _make_forward(mod, fp8="lm_head" not in name):
                def _forward(input):
                    return linear_fn.apply(input, mod.weight, mod.bias, fp8)

                return _forward

            module.forward = _make_forward(module)
            count += 1

    if count:
        logger.info("Replaced %d nn.Linear forward with ATOM TunedGemm.mm()", count)

    # Megatron path: patch _do_gemm only if the model contains Lumen parallel linears.
    try:
        from atomrl.lumen.modules.parallel_linear import (
            LumenColumnParallelLinear,
            LumenRowParallelLinear,
        )

        has_parallel = any(
            isinstance(m, (LumenColumnParallelLinear, LumenRowParallelLinear))
            for m in model.modules()
        )
    except ImportError:
        has_parallel = False

    if has_parallel:
        import atomrl.lumen.modules.parallel_linear as _pl

        _orig_do_gemm = _pl._do_gemm

        def _tuned_do_gemm(
            input_,
            weight,
            bias,
            scaling_manager,
            scaling_type,
            fp8_dtype,
            block_size,
            gradient_accumulation_fusion=False,
            delay_wgrad=False,
            deferred_wgrad=None,
            activation_tensor_id=None,
            pre_quantized_input=None,
            use_gemm_bf16=False,
        ):
            if scaling_type != "none" or delay_wgrad:
                return _orig_do_gemm(
                    input_,
                    weight,
                    bias,
                    scaling_manager,
                    scaling_type,
                    fp8_dtype,
                    block_size,
                    gradient_accumulation_fusion,
                    delay_wgrad,
                    deferred_wgrad,
                    activation_tensor_id,
                    pre_quantized_input,
                    use_gemm_bf16,
                )
            return stable_tgemm_mm(tgemm, input_, weight, bias, input_.dtype)

        _pl._do_gemm = _tuned_do_gemm
        logger.info("ATOM rollout: patched parallel linear GEMM to use TunedGemm.mm()")

    return count
