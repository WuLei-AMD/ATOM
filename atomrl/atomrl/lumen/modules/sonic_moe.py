# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""SonicMoE expert adapter for Megatron-Core MoE layers (BF16)."""

from __future__ import annotations

import os
from collections.abc import Iterable, MutableMapping

import torch
import torch.nn as nn
from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory
from megatron.core.utils import get_pg_rank

_EXPERT_BWD_RANGES: list[torch.autograd.profiler.record_function] = []


class _SonicMoEExpertsBwdClose(torch.autograd.Function):
    """Inner node: closes ``SonicMoE.experts.bwd`` after expert backward."""

    @staticmethod
    def forward(ctx, hidden: torch.Tensor) -> torch.Tensor:
        return hidden

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        if _EXPERT_BWD_RANGES:
            _EXPERT_BWD_RANGES.pop().__exit__(None, None, None)
        return grad


class _SonicMoEExpertsBwdOpen(torch.autograd.Function):
    """Outer node: opens ``SonicMoE.experts.bwd`` before expert backward."""

    @staticmethod
    def forward(ctx, hidden: torch.Tensor) -> torch.Tensor:
        return hidden

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        rec = torch.autograd.profiler.record_function("SonicMoE.experts.bwd")
        rec.__enter__()
        _EXPERT_BWD_RANGES.append(rec)
        return grad


def _profiled_experts(hidden: torch.Tensor, run):
    """Time expert GEMM forward and the matching autograd backward separately."""
    hidden = _SonicMoEExpertsBwdClose.apply(hidden)
    with torch.profiler.record_function("SonicMoE.experts.fwd"):
        output = run(hidden)
    return _SonicMoEExpertsBwdOpen.apply(output)


def _expert_weights(experts: nn.Module) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Return FC1/FC2 weights in local-expert order."""
    if hasattr(experts, "linear_fc1") and hasattr(experts, "linear_fc2"):
        count = int(experts.num_local_experts)
        fc1 = [getattr(experts.linear_fc1, f"weight{i}") for i in range(count)]
        fc2 = [getattr(experts.linear_fc2, f"weight{i}") for i in range(count)]
        return fc1, fc2

    if hasattr(experts, "local_experts"):
        local_experts: Iterable[nn.Module] = experts.local_experts
        fc1 = [expert.linear_fc1.weight for expert in local_experts]
        fc2 = [expert.linear_fc2.weight for expert in local_experts]
        return fc1, fc2

    raise TypeError(f"Unsupported Megatron expert implementation: {type(experts).__name__}")


def _pop_expert_weights(
    state_dict: MutableMapping[str, torch.Tensor],
    prefix: str,
    stem: str,
    count: int,
) -> list[torch.Tensor] | None:
    """Remove and return per-expert checkpoint tensors for one linear layer."""
    sequential_keys = [
        f"{prefix}local_experts.{index}.{stem}.weight" for index in range(count)
    ]
    grouped_keys = [f"{prefix}{stem}.weight{index}" for index in range(count)]
    keys = sequential_keys if all(key in state_dict for key in sequential_keys) else grouped_keys
    if not all(key in state_dict for key in keys):
        return None

    weights = [state_dict.pop(key) for key in keys]
    for index in range(count):
        for extra_key in (
            f"{prefix}local_experts.{index}.{stem}._extra_state",
            f"{prefix}{stem}._extra_state{'' if index == 0 else index}",
        ):
            state_dict.pop(extra_key, None)
    return weights


def _stacked_expert_factory(
    tensor: torch.Tensor,
    *,
    prefix: str,
    layer_name: str,
    ep_rank: int,
    ep_size: int,
    replica_id: tuple[int, int, int],
    sharded_offsets: tuple,
    split_swiglu: bool,
    singleton_local_shards: bool,
    native_weight_layout: bool,
) -> ShardedTensorFactory:
    """Expose stacked Sonic weights using Megatron's per-expert checkpoint layout."""
    local_key = f"{prefix}{'w1' if layer_name == 'linear_fc1' else 'w2'}"
    num_local_experts = tensor.shape[0]
    num_global_experts = ep_size * num_local_experts

    @torch.no_grad()
    def build_fn(key, data, factory_replica_id, flattened_range):
        if flattened_range is not None:
            raise ValueError("Flattened optimizer ranges are not supported for SonicMoE")
        shards = []
        for local_index in range(num_local_experts):
            global_index = ep_rank * num_local_experts + local_index
            expert_tensor = (
                data[local_index] if native_weight_layout else data[local_index].transpose(0, 1)
            )
            if singleton_local_shards:
                checkpoint_key = f"{prefix}experts.{global_index}.{layer_name}.weight"
                expert_offsets = sharded_offsets
                prepend_axis_num = len(sharded_offsets)
            else:
                checkpoint_key = f"{prefix}experts.{layer_name}.weight"
                expert_offsets = (
                    *sharded_offsets,
                    (len(sharded_offsets), global_index, num_global_experts),
                )
                prepend_axis_num = len(sharded_offsets) + 1

            if split_swiglu:
                gate, up = torch.chunk(expert_tensor, 2, dim=0)
                for part, value in enumerate((gate, up)):
                    part_key = (
                        f"{checkpoint_key}_{'w' if part == 0 else 'v'}"
                        if singleton_local_shards
                        else checkpoint_key
                    )
                    shards.append(
                        ShardedTensor.from_rank_offsets(
                            part_key,
                            value,
                            *expert_offsets,
                            (prepend_axis_num, part, 2),
                            replica_id=factory_replica_id,
                            prepend_axis_num=prepend_axis_num,
                        )
                    )
            else:
                shards.append(
                    ShardedTensor.from_rank_offsets(
                        checkpoint_key,
                        expert_tensor,
                        *expert_offsets,
                        replica_id=factory_replica_id,
                        prepend_axis_num=prepend_axis_num,
                    )
                )
        return shards

    def merge_fn(loaded):
        if split_swiglu:
            experts = [
                torch.cat((loaded[index], loaded[index + 1]), dim=0)
                for index in range(0, len(loaded), 2)
            ]
        else:
            experts = list(loaded)
        stacked = torch.stack(experts, dim=0)
        return stacked.contiguous() if native_weight_layout else stacked.transpose(1, 2).contiguous()

    return ShardedTensorFactory(
        key=local_key,
        data=tensor,
        build_fn=build_fn,
        merge_fn=merge_fn,
        replica_id=replica_id,
    )


class SonicMoEExperts(nn.Module):
    """Megatron expert interface backed by SonicMoE kernels.

    Megatron dispatches and permutes token/expert assignments before invoking
    this module. The pre-routed SonicMoE entry point consumes those assignments
    and performs both expert GEMMs, SwiGLU, routed-weight multiplication, and
    their backward passes.

    ``SONIC_MOE_GEMM_BACKEND=flydsl`` (default) runs the FlyDSL gfx950 kernels;
    ``triton`` runs ``aiter.ops.triton.sonicmoe``, which needs an AITER build
    that ships it.
    """

    def __init__(self, experts: nn.Module):
        super().__init__()
        self.config = experts.config
        self.num_local_experts = int(experts.num_local_experts)
        self.ep_group = getattr(experts, "ep_group", None)
        self.tp_group = getattr(experts, "tp_group", None)
        self.dp_group = getattr(experts, "dp_group", None)
        self.gemm_backend = os.environ.get("SONIC_MOE_GEMM_BACKEND", "flydsl")
        if self.gemm_backend not in ("triton", "flydsl"):
            raise ValueError("SONIC_MOE_GEMM_BACKEND must be 'flydsl' or 'triton'")
        self.native_weight_layout = (
            self.gemm_backend == "flydsl"
            and os.environ.get("SONIC_MOE_FLYDSL_NATIVE", "1") != "0"
        )
        if getattr(self.config, "add_bias_linear", False):
            raise ValueError("SonicMoE integration currently requires --disable-bias-linear")
        if not getattr(self.config, "gated_linear_unit", False):
            raise ValueError("SonicMoE integration currently requires a gated activation (SwiGLU)")
        if getattr(self.config, "expert_tensor_parallel_size", 1) != 1:
            raise ValueError("SonicMoE integration currently requires expert tensor parallel size 1")

        fc1, fc2 = _expert_weights(experts)
        stacked_w1 = torch.stack([weight.detach() for weight in fc1], dim=0)
        stacked_w2 = torch.stack([weight.detach() for weight in fc2], dim=0)
        if not self.native_weight_layout:
            stacked_w1 = stacked_w1.transpose(1, 2)
            stacked_w2 = stacked_w2.transpose(1, 2)
        self.w1 = nn.Parameter(stacked_w1.contiguous())
        self.w2 = nn.Parameter(stacked_w2.contiguous())
        for parameter in self.parameters():
            parameter.allreduce = False
        self._register_load_state_dict_pre_hook(self._remap_checkpoint_state)

    def _remap_checkpoint_state(
        self,
        state_dict: MutableMapping[str, torch.Tensor],
        prefix: str,
        *args,
    ) -> None:
        """Map SequentialMLP or grouped-MLP checkpoint keys to Sonic storage."""
        for key, stem in ((f"{prefix}w1", "linear_fc1"), (f"{prefix}w2", "linear_fc2")):
            if key in state_dict:
                continue
            weights = _pop_expert_weights(state_dict, prefix, stem, self.num_local_experts)
            if weights is not None:
                value = torch.stack(weights, dim=0)
                state_dict[key] = (
                    value.contiguous()
                    if self.native_weight_layout
                    else value.transpose(1, 2).contiguous()
                )
        for key, parameter in ((f"{prefix}w1", self.w1), (f"{prefix}w2", self.w2)):
            value = state_dict.get(key)
            if value is not None and value.shape != parameter.shape:
                transposed = value.transpose(1, 2)
                if transposed.shape == parameter.shape:
                    state_dict[key] = transposed.contiguous()

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Return SequentialMLP-compatible distributed checkpoint shards."""
        metadata = metadata or {}
        singleton_local_shards = metadata.get("singleton_local_shards", False)
        ep_rank = get_pg_rank(self.ep_group)
        ep_size = self.ep_group.size() if self.ep_group is not None else 1
        replica_id = (0, get_pg_rank(self.tp_group), get_pg_rank(self.dp_group))
        return {
            f"{prefix}{name}": _stacked_expert_factory(
                tensor,
                prefix=prefix,
                layer_name=layer_name,
                ep_rank=ep_rank,
                ep_size=ep_size,
                replica_id=replica_id,
                sharded_offsets=sharded_offsets,
                split_swiglu=layer_name == "linear_fc1",
                singleton_local_shards=singleton_local_shards,
                native_weight_layout=self.native_weight_layout,
            )
            for name, tensor, layer_name in (
                ("w1", self.w1, "linear_fc1"),
                ("w2", self.w2, "linear_fc2"),
            )
        }

    def forward(
        self,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert,
        permuted_probs: torch.Tensor,
    ):
        if isinstance(tokens_per_expert, tuple):
            cpu_counts, gpu_counts = tokens_per_expert
            counts_source = gpu_counts if gpu_counts is not None else cpu_counts
        else:
            counts_source = tokens_per_expert

        if self.gemm_backend == "flydsl":
            from atomrl.lumen.ops.moe.flydsl_grouped import flydsl_pre_routed

            def _run(hidden):
                return flydsl_pre_routed(
                    hidden,
                    counts_source,
                    permuted_probs,
                    self.w1,
                    self.w2,
                    native_weight_layout=self.native_weight_layout,
                )

            return _profiled_experts(permuted_local_hidden_states, _run), None

        # Device-side counts: AITER builds cu_seqlens on the GPU, so a .cpu()
        # here would add a host wait per layer.
        counts = torch.as_tensor(counts_source, dtype=torch.int32)
        from aiter.ops.triton.sonicmoe import SonicMoEActivationType, moe_pre_routed_inputs

        def _run(hidden):
            output, _expert_frequency = moe_pre_routed_inputs(
                hidden,
                permuted_probs.reshape(-1).float(),
                counts,
                self.w1,
                None,
                self.w2,
                None,
                torch.cuda.current_stream().cuda_stream,
                SonicMoEActivationType.SWIGLU,
                False,
                True,
            )
            return output

        return _profiled_experts(permuted_local_hidden_states, _run), None


def replace_megatron_moe_experts(model: nn.Module) -> int:
    """Replace Megatron ``MoELayer.experts`` modules with SonicMoE adapters."""
    replaced = 0
    for module in model.modules():
        if type(module).__name__ != "MoELayer" or not hasattr(module, "experts"):
            continue
        if isinstance(module.experts, SonicMoEExperts):
            continue
        module.experts = SonicMoEExperts(module.experts)
        replaced += 1
    return replaced


__all__ = ["SonicMoEExperts", "replace_megatron_moe_experts"]
