# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""IMPORT-phase patches for the Megatron alltoall MoE dispatcher and router.

* ``moe_permute_fusion``: back ``--moe-permute-fusion`` with
  :mod:`atomrl.lumen.ops.moe.megatron_permute` when TE is absent, or over
  TE's ops with ``LUMEN_MOE_PERMUTE_OVER_TE=1``.
* ``moe_async_split_metadata`` (``LUMEN_MOE_ASYNC_SPLITS=1``): compute EP
  split metadata on the D2H side stream so it overlaps permute 1.
* ``moe_device_alltoall`` (``LUMEN_MOE_DEVICE_A2A=1``): keep split tensors on
  the device and hand RCCL a pinned host snapshot at launch.
* ``a2a_overlap_layer_release``: free each layer's schedule nodes after its
  backward under ``--overlap-moe-expert-parallel-comm``.
* ``router_bwd_bf16`` (``LUMEN_ROUTER_BWD_BF16=1``): fp32-router GEMMs on
  bf16 inputs with fp32 accumulation.
"""

from __future__ import annotations

import logging
import os

import torch

from atomrl.lumen.patches.registry import PatchPhase, register_patch

logger = logging.getLogger(__name__)


def _env_on(name: str) -> bool:
    return os.environ.get(name, "0") == "1"


# ── Fused permutation without Transformer Engine ────────────────────────────


def install_moe_permute_fusion() -> None:
    """Route Megatron's ``fused=True`` permute calls to the Lumen GPU-only ops."""
    try:
        from megatron.core.transformer.moe import moe_utils, token_dispatcher
    except ImportError:
        return
    if getattr(moe_utils, "_lumen_permute_fusion_patched", False):
        return
    if (
        getattr(moe_utils, "HAVE_TE", False)
        and moe_utils.fused_permute is not None
        and not _env_on("LUMEN_MOE_PERMUTE_OVER_TE")
    ):
        return

    from atomrl.lumen.ops.moe import megatron_permute as mp

    orig_permute = moe_utils.permute
    orig_unpermute = moe_utils.unpermute
    orig_sort_chunks = moe_utils.sort_chunks_by_idxs

    def permute(
        tokens, routing_map, probs=None, num_out_tokens=None, fused=False, drop_and_pad=False
    ):
        if not fused or drop_and_pad:
            return orig_permute(
                tokens, routing_map, probs=probs, num_out_tokens=num_out_tokens,
                fused=False, drop_and_pad=drop_and_pad,
            )
        if probs is None:
            permuted, row_id_map = mp.fused_permute(tokens, routing_map, num_out_tokens)
            return permuted, None, row_id_map
        return mp.fused_permute_with_probs(tokens, probs, routing_map, num_out_tokens)

    def unpermute(
        permuted_tokens, sorted_indices, restore_shape, probs=None, routing_map=None,
        fused=False, drop_and_pad=False,
    ):
        if not fused or drop_and_pad:
            return orig_unpermute(
                permuted_tokens, sorted_indices, restore_shape, probs=probs,
                routing_map=routing_map, fused=False, drop_and_pad=drop_and_pad,
            )
        return mp.fused_unpermute(
            permuted_tokens, sorted_indices, merging_probs=probs, restore_shape=restore_shape
        )

    def sort_chunks_by_idxs(input, split_sizes, sorted_idxs, probs=None, fused=False):
        if not fused:
            return orig_sort_chunks(input, split_sizes, sorted_idxs, probs=probs, fused=False)
        if probs is None:
            return mp.fused_sort_chunks_by_index(input, split_sizes, sorted_idxs), None
        return mp.fused_sort_chunks_by_index_with_probs(input, probs, split_sizes, sorted_idxs)

    for module in (moe_utils, token_dispatcher):
        module.permute = permute
        module.unpermute = unpermute
        module.sort_chunks_by_idxs = sort_chunks_by_idxs
    # TransformerConfig.__post_init__ rejects --moe-permute-fusion unless these
    # names are non-None.
    moe_utils.fused_permute = mp.fused_permute
    moe_utils.fused_permute_with_probs = mp.fused_permute_with_probs
    moe_utils.fused_unpermute = mp.fused_unpermute
    moe_utils.fused_sort_chunks_by_index = mp.fused_sort_chunks_by_index
    moe_utils.fused_sort_chunks_by_index_with_probs = mp.fused_sort_chunks_by_index_with_probs
    moe_utils._lumen_permute_fusion_patched = True
    logger.info("Megatron --moe-permute-fusion backed by Lumen GPU permute ops")


# ── MoE split-size D2H: overlap count all-gather with permute 1 ─────────────


def _split_sizes_on_host(value):
    """Materialize A2A split sizes after the D2H event has been synchronized."""
    if value is None or isinstance(value, list):
        return value
    if torch.is_tensor(value):
        if value.is_cuda:
            value = value.cpu()
        return [int(item) for item in value.tolist()]
    return [int(item) for item in value]


def _pinned_d2h(cached, tensor):
    """Queue a D2H into pinned memory. Pageable ``.to(cpu)`` would sync immediately."""
    if tensor is None or not torch.is_tensor(tensor) or not tensor.is_cuda:
        return cached, tensor
    if cached is None or cached.shape != tensor.shape or cached.dtype != tensor.dtype:
        cached = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
    cached.copy_(tensor, non_blocking=True)
    tensor.record_stream(torch.cuda.current_stream())
    return cached, cached


def _graph_captures_moe(config) -> bool:
    if getattr(config, "cuda_graph_impl", "none") == "none":
        return False
    scope = getattr(config, "cuda_graph_scope", None)
    if isinstance(scope, str):
        return scope != "attn"
    if not scope:
        return True
    return any(getattr(s, "name", str(s)) != "attn" for s in scope)


def install_moe_async_split_metadata() -> None:
    """Hide EP split metadata behind permute 1 and keep expert counts on the GPU.

    Megatron all-gathers ``tokens_per_expert`` on the default stream, then
    D2Hs split sizes into pageable memory before permute 1, which blocks the
    host and keeps the following permute from overlapping it.

    With ``LUMEN_MOE_DEVICE_A2A=1`` the split tensors stay on the device and
    the sync point only waits on the D2H event from the compute stream;
    otherwise it synchronizes the event and converts the splits to host lists.
    """
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

    if getattr(MoEAlltoAllTokenDispatcher, "_lumen_async_splits_patched", False):
        return

    orig_preprocess = MoEAlltoAllTokenDispatcher.preprocess
    orig_dtoh = MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize
    device_a2a = _env_on("LUMEN_MOE_DEVICE_A2A")

    def _supported(dispatcher) -> bool:
        config = dispatcher.config
        if dispatcher.drop_and_pad:
            return False
        if dispatcher.ep_size <= 1 and dispatcher.tp_size <= 1:
            return False
        if config.moe_expert_capacity_factor is not None:
            return False
        if getattr(config, "moe_router_padding_for_fp8", False) or getattr(
            config, "moe_router_padding_for_quantization", False
        ):
            return False
        return not _graph_captures_moe(config)

    def _patched_preprocess(self, routing_map):
        if not _supported(self):
            self._lumen_async_splits = False
            return orig_preprocess(self, routing_map)

        ready = torch.cuda.current_stream().record_event()
        self.cuda_dtoh_stream.wait_event(ready)
        with torch.cuda.stream(self.cuda_dtoh_stream):
            tokens_per_expert = orig_preprocess(self, routing_map)
            if device_a2a and torch.is_tensor(self.output_splits) and self.output_splits.is_cuda:
                # The GPU split tensors stay in place; RCCL reads the pinned
                # snapshot once this D2H finishes.
                self._lumen_pinned_input, pinned_in = _pinned_d2h(
                    getattr(self, "_lumen_pinned_input", None), self.input_splits
                )
                self._lumen_pinned_output, pinned_out = _pinned_d2h(
                    getattr(self, "_lumen_pinned_output", None), self.output_splits
                )
                event = self.cuda_dtoh_stream.record_event()
                for gpu_tensor, pinned in (
                    (self.input_splits, pinned_in),
                    (self.output_splits, pinned_out),
                ):
                    if torch.is_tensor(gpu_tensor):
                        gpu_tensor._lumen_pinned_splits = pinned
                        gpu_tensor._lumen_rows_event = event
            else:
                self._lumen_pinned_input, self.input_splits = _pinned_d2h(
                    getattr(self, "_lumen_pinned_input", None), self.input_splits
                )
                self._lumen_pinned_output, self.output_splits = _pinned_d2h(
                    getattr(self, "_lumen_pinned_output", None), self.output_splits
                )
                self._lumen_pinned_output_tp, self.output_splits_tp = _pinned_d2h(
                    getattr(self, "_lumen_pinned_output_tp", None), self.output_splits_tp
                )
            self.d2h_event = self.cuda_dtoh_stream.record_event()
        self._lumen_async_splits = True
        return tokens_per_expert

    def _patched_dtoh(self, point, tokens_per_expert=None):
        if not getattr(self, "_lumen_async_splits", False):
            return orig_dtoh(self, point, tokens_per_expert)
        if point == self.cuda_sync_point:
            event = getattr(self, "d2h_event", None)
            if device_a2a:
                if event is not None:
                    torch.cuda.current_stream().wait_event(event)
            else:
                if event is not None:
                    event.synchronize()
                self.input_splits = _split_sizes_on_host(self.input_splits)
                self.output_splits = _split_sizes_on_host(self.output_splits)
                self.output_splits_tp = _split_sizes_on_host(self.output_splits_tp)
        return tokens_per_expert

    MoEAlltoAllTokenDispatcher.preprocess = _patched_preprocess
    MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize = _patched_dtoh
    MoEAlltoAllTokenDispatcher._lumen_async_splits_patched = True


def _host_split_list(value):
    """Host split list. Synchronize only if the side-stream D2H is not done."""
    if value is None or isinstance(value, list):
        return value
    pinned = getattr(value, "_lumen_pinned_splits", None)
    event = getattr(value, "_lumen_rows_event", None)
    if pinned is not None and event is not None:
        if not event.query():
            event.synchronize()
        return [int(item) for item in pinned.tolist()]
    return _split_sizes_on_host(value)


def install_moe_device_alltoall() -> None:
    """Give RCCL host split lists without waiting when the D2H already finished.

    ``_AllToAll`` stores the host lists it receives on ``ctx``, so the
    backward all-to-all does not read the reused pinned buffers again.
    """
    import megatron.core.tensor_parallel.mappings as mappings

    if getattr(mappings._AllToAll, "_lumen_device_a2a", False):
        return

    orig_forward = mappings._AllToAll.forward

    def _device_forward(ctx, group, input, output_split_sizes, input_split_sizes):
        if (
            torch.is_tensor(output_split_sizes)
            and torch.is_tensor(input_split_sizes)
            and output_split_sizes.is_cuda
            and input_split_sizes.is_cuda
        ):
            output_split_sizes = _host_split_list(output_split_sizes)
            input_split_sizes = _host_split_list(input_split_sizes)
        return orig_forward(ctx, group, input, output_split_sizes, input_split_sizes)

    mappings._AllToAll.forward = staticmethod(_device_forward)
    mappings._AllToAll._lumen_device_a2a = True


# ── Combined 1F1B: free each backward layer as soon as it finishes ──────────

_LAYER_NODE_NAMES = ("attn", "post_attn", "moe_dispatch", "mlp", "moe_combine", "mtp_post_process")


def install_a2a_overlap_layer_release() -> None:
    """Release a layer's schedule nodes right after its backward (Megatron 0.15).

    ``TransformerLayerNode._release_state`` overrides the base method without
    clearing ``inputs``/``output``, so with ``--overlap-moe-expert-parallel-comm``
    every layer's detached inputs and outputs of the backward microbatch stay
    alive until the whole chunk finishes, while the next microbatch's forward
    allocates its own. Later Megatron pops and releases each layer instead.
    The first layer keeps its nodes for the deferred ``attn.backward_dw()``.
    """
    try:
        from megatron.core.models.common import model_chunk_schedule_plan as plan_mod
    except ImportError:
        return
    layer_cls = plan_mod.TransformerLayerSchedulePlan
    if getattr(layer_cls, "_lumen_layer_release", False):
        return
    if hasattr(plan_mod.TransformerModelChunkSchedulePlan, "pop_layer"):
        return

    orig_run = layer_cls.run

    def run(f_layer, b_layer, f_input=None, b_grad=None, is_last_layer_in_bwd=False):
        out = orig_run(
            f_layer, b_layer, f_input=f_input, b_grad=b_grad,
            is_last_layer_in_bwd=is_last_layer_in_bwd,
        )
        if b_layer is not None and not is_last_layer_in_bwd:
            for name in _LAYER_NODE_NAMES:
                node = getattr(b_layer, name, None)
                if node is None:
                    continue
                if hasattr(node, "inputs"):
                    node.inputs = None
                    node.output = None
                setattr(b_layer, name, None)
            b_layer.layer_state = None
        return out

    layer_cls.run = staticmethod(run)
    layer_cls._lumen_layer_release = True


# ── Router GEMMs on bf16 inputs ─────────────────────────────────────────────


def install_router_bwd_bf16() -> None:
    """Run the fp32 router's backward GEMMs on bf16 inputs, accumulating in fp32.

    Megatron otherwise casts the activations to fp32 before the input and
    weight gradients. Without TE, the forward is also switched from an fp32
    GEMM to bf16 inputs with fp32 output, which is what TE's
    ``te_general_gemm`` computes.
    """
    from megatron.core.transformer.moe import moe_utils

    cls = moe_utils.RouterGatingLinearFunction
    if getattr(cls, "_lumen_bwd_bf16", False):
        return
    te_general_gemm = getattr(moe_utils, "te_general_gemm", None)
    orig_forward = cls.forward
    orig_backward = cls.backward

    def forward(ctx, inp, weight, bias, router_dtype):
        if te_general_gemm is not None or router_dtype != torch.float32 or bias is not None:
            return orig_forward(ctx, inp, weight, bias, router_dtype)
        ctx.save_for_backward(inp, weight, bias)
        ctx.router_dtype = router_dtype
        ctx.input_dtype = inp.dtype
        ctx.weight_dtype = weight.dtype
        inp_shape = inp.shape
        inp2d = inp.reshape(-1, inp_shape[-1])
        weight_bf16 = weight.to(torch.bfloat16)
        output = torch.mm(inp2d.to(torch.bfloat16), weight_bf16.t(), out_dtype=torch.float32)
        return output.view(*inp_shape[:-1], -1)

    def backward(ctx, grad_output):
        if ctx.router_dtype != torch.float32:
            return orig_backward(ctx, grad_output)
        inp, weight, bias = ctx.saved_tensors
        inp_shape = inp.shape
        inp = inp.reshape(-1, inp_shape[-1]).to(torch.bfloat16)
        grad_output = grad_output.reshape(-1, grad_output.shape[-1])
        grad_bf16 = grad_output.to(torch.bfloat16)
        weight_bf16 = weight.to(torch.bfloat16)
        if te_general_gemm is not None:
            grad_input = te_general_gemm(weight_bf16, grad_bf16, torch.float32, layout="NN", grad=True)[0]
            grad_weight = te_general_gemm(inp, grad_bf16, torch.float32, layout="NT", grad=True)[0]
        else:
            grad_input = torch.mm(grad_bf16, weight_bf16, out_dtype=torch.float32)
            grad_weight = torch.mm(grad_bf16.t(), inp, out_dtype=torch.float32)
        grad_bias = grad_output.sum(dim=0).to(ctx.weight_dtype) if bias is not None else None
        return (
            grad_input.to(ctx.input_dtype).view(inp_shape),
            grad_weight.to(ctx.weight_dtype),
            grad_bias,
            None,
        )

    cls.forward = staticmethod(forward)
    cls.backward = staticmethod(backward)
    cls._lumen_bwd_bf16 = True
    logger.info("Router GEMMs: bf16 inputs, fp32 accumulate")


register_patch(
    "moe_permute_fusion",
    PatchPhase.IMPORT,
    description="Lumen GPU-only permute ops behind --moe-permute-fusion when TE is absent",
    tags=frozenset({"core", "moe", "megatron"}),
)(install_moe_permute_fusion)

register_patch(
    "moe_async_split_metadata",
    PatchPhase.IMPORT,
    description="Compute alltoall split metadata on the D2H side stream",
    enabled=lambda: _env_on("LUMEN_MOE_ASYNC_SPLITS"),
    tags=frozenset({"core", "moe", "megatron"}),
)(install_moe_async_split_metadata)

register_patch(
    "moe_device_alltoall",
    PatchPhase.IMPORT,
    description="Pinned host split snapshots for device-resident alltoall splits",
    enabled=lambda: _env_on("LUMEN_MOE_DEVICE_A2A"),
    tags=frozenset({"core", "moe", "megatron"}),
)(install_moe_device_alltoall)

register_patch(
    "a2a_overlap_layer_release",
    PatchPhase.IMPORT,
    description="Free each backward layer's schedule nodes in combined 1F1B",
    tags=frozenset({"core", "moe", "megatron"}),
)(install_a2a_overlap_layer_release)

register_patch(
    "router_bwd_bf16",
    PatchPhase.IMPORT,
    description="fp32 router GEMMs on bf16 inputs with fp32 accumulation",
    enabled=lambda: _env_on("LUMEN_ROUTER_BWD_BF16"),
    tags=frozenset({"core", "moe", "megatron"}),
)(install_router_bwd_bf16)
