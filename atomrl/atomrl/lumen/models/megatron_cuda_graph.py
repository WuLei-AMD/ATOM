# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Attention-only CUDA graphs on top of Megatron's local CUDA graph manager.

With ``cuda_graph_impl=local``, Megatron attaches a ``CudaGraphManager`` to
whole ``TransformerLayer`` modules, and that does not work for MoE models:

* Megatron-LM 0.15 ignores ``cuda_graph_scope`` on this path, so each layer
  graph captures its MoE block too. MoE token counts change every step, so
  that graph cannot be replayed.
* Megatron Core 0.17 builds no manager for ``MoETransformerLayer`` when the
  scope is ``attn``, so nothing is graphed.

This module graphs attention only:

1. Remove the layer-level manager from each ``TransformerLayer``, so the layer
   runs eagerly and MoE stays eager.
2. Attach a ``CudaGraphManager`` to each layer's ``self_attention``. The
   attention module is a plain ``MegatronModule``, so its class is swapped for a
   subclass whose ``__call__`` routes through that manager. The manager calls
   the class-level ``forward``, not the routed ``__call__``, so there is no
   recursion.

Megatron's TE path with ``--cuda-graph-scope attn`` graphs
``TransformerLayer._forward_attention`` instead, which also covers the input
layernorm and the attention residual add. Lumen fuses the input layernorm into
``linear_qkv``, so the only difference is that the residual add stays eager here.
"""

from __future__ import annotations

import gc
import inspect
import weakref

import torch


def _scope_names(scope) -> set[str]:
    """Normalize ``cuda_graph_scope`` to a set of names.

    Megatron stores it as a string in some versions and as a list of
    ``CudaGraphScope`` enums in others.
    """
    values = scope if isinstance(scope, (list, tuple, set)) else [scope]
    return {str(getattr(v, "name", v)) for v in values}


def wants_attention_cuda_graph(args) -> bool:
    """True when the run asks for local CUDA graphs restricted to attention."""
    return getattr(args, "cuda_graph_impl", "none") == "local" and "attn" in _scope_names(
        getattr(args, "cuda_graph_scope", "full")
    )


def allow_attention_graphs_with_ep_overlap() -> None:
    """Let attention-only local graphs pass Megatron's EP-overlap config check.

    Megatron Core 0.17 requires ``cuda_graph_impl=transformer_engine`` whenever
    ``overlap_moe_expert_parallel_comm`` is on. The attention-only path never
    graphs MoE, and combined 1F1B reaches attention through
    ``TransformerLayer._forward_attention``, so that requirement does not apply.
    The config is validated as the equivalent TE attn-scope config instead.
    """
    from megatron.core.transformer.transformer_config import TransformerConfig

    original = TransformerConfig.__post_init__
    if getattr(original, "_attention_graph_ep_overlap", False):
        return

    def __post_init__(self):
        if not (
            self.cuda_graph_impl == "local"
            and getattr(self, "overlap_moe_expert_parallel_comm", False)
            and _scope_names(self.cuda_graph_scope) == {"attn"}
        ):
            return original(self)
        self.cuda_graph_impl = "transformer_engine"
        try:
            original(self)
        finally:
            self.cuda_graph_impl = "local"

    __post_init__._attention_graph_ep_overlap = True
    TransformerConfig.__post_init__ = __post_init__


class _AttentionGraphMixin:
    """Routes ``__call__`` through the attention module's CUDA graph manager."""

    def __call__(self, *args, **kwargs):
        if "cudagraph_manager" not in self._modules:
            return super().__call__(*args, **kwargs)
        layer = self._cuda_graph_layer_ref()
        is_first = getattr(layer, "current_microbatch", 0) == 0
        manager = self.cudagraph_manager
        if hasattr(manager, "set_is_first_microbatch"):
            manager.set_is_first_microbatch(is_first)
        else:
            manager.is_first_microbatch = is_first
        return manager(self, args, kwargs)


def _graphed_class(cls: type) -> type:
    return type(f"CudaGraphed{cls.__name__}", (_AttentionGraphMixin, cls), {})


def _new_manager(config):
    from megatron.core.transformer.cuda_graphs import CudaGraphManager

    if "vp_stage" in inspect.signature(CudaGraphManager.__init__).parameters:
        return CudaGraphManager(config, vp_stage=None)
    return CudaGraphManager(config)


def _keep_graph_buffers_private() -> None:
    """Stop Megatron Core 0.17 from handing graph buffers to other graphs.

    After capturing a forward graph, Megatron returns its static input buffer to
    a shared pool, and the next graph with the same shape takes it over. That is
    only safe when the input is written by the previous graph's output, which
    holds for whole-layer graphs. Attention inputs come from eager code, so all
    attention graphs would share one input buffer, and each backward replay
    would read whichever layer wrote it last.
    """
    try:
        from megatron.core.transformer.cuda_graphs import TensorReusePool
    except ImportError:
        return
    TensorReusePool.insert = lambda self, tensor: None


_GROUPED_POOL_MANAGERS: list = []


def _group_runner_mempools() -> None:
    """Give each group of graph runners its own memory pool before capture.

    Megatron captures all graphs into one pool, and a graph may reuse memory
    freed by graphs captured before it. That is only safe when graphs replay in
    the order they were recorded, and Megatron records only the first forward
    and backward of each runner.

    Combined 1F1B pairs the forward of microbatch i+1 with the backward of
    microbatch i, running layer k's forward next to layer N-1-k's backward.
    Attention in the first half of the layers runs the next forward before the
    previous backward, so it alternates between two runners; the second half
    needs one. Runners grouped by (runners in their manager, runner index)
    replay in their recorded order, so each group can share one pool.
    """
    from megatron.training import print_rank_0

    pools = {}
    group_sizes = {}
    for manager_ref in _GROUPED_POOL_MANAGERS:
        manager = manager_ref()
        if manager is None:
            continue
        runners = manager.cudagraph_runners
        for index, runner in enumerate(runners):
            key = (len(runners), index)
            if key not in pools:
                pools[key] = torch.cuda.graph_pool_handle()
            if hasattr(runner, "fwd_mempool"):
                # Megatron-LM 0.15: separate forward and backward pool attributes.
                runner.fwd_mempool = runner.bwd_mempool = pools[key]
            else:
                runner.mempool = pools[key]
            group_sizes[key] = group_sizes.get(key, 0) + 1

    print_rank_0(
        "CUDA graph mempool groups (runners per manager, runner index) -> runners: "
        + ", ".join(f"{key}: {count}" for key, count in sorted(group_sizes.items()))
    )


def _group_mempools_at_capture(manager) -> None:
    """Assign grouped memory pools to ``manager``'s runners before graph capture."""
    from megatron.core.transformer.cuda_graphs import _CudagraphGlobalRecord

    _GROUPED_POOL_MANAGERS.append(weakref.ref(manager))
    original = _CudagraphGlobalRecord.create_cudagraphs.__func__
    if getattr(original, "_groups_mempools", False):
        return

    def create_cudagraphs(cls):
        if not cls.cudagraph_created and cls.cudagraph_record:
            _group_runner_mempools()
        original(cls)

    create_cudagraphs._groups_mempools = True
    _CudagraphGlobalRecord.create_cudagraphs = classmethod(create_cudagraphs)


def _collect_garbage_once_at_capture() -> None:
    """Run one ``gc.collect()`` after capture instead of one per attention graph.

    Megatron collects garbage after the forward capture of the last layer and the
    backward capture of the first layer. It locates those layers only for
    ``TransformerLayer`` runners, so every attention runner counts as both first
    and last and each capture pays a full collection (about 45 s for 144 graphs
    on Qwen3-30B-A3B). The flags also make replay clone the graph outputs and
    input grads, which attention graphs need, so they are only cleared while
    capturing.
    """
    from megatron.core.transformer.cuda_graphs import _CudagraphGlobalRecord

    if getattr(_CudagraphGlobalRecord, "_lumen_collects_once", False):
        return
    original = _CudagraphGlobalRecord.create_cudagraphs.__func__

    def create_cudagraphs(cls):
        runners = {}
        if not cls.cudagraph_created:
            for record in cls.cudagraph_record:
                runner = record[0]
                if hasattr(runner.base_module, "_cuda_graph_layer_ref"):
                    runners[id(runner)] = runner
        flags = [(r, r.is_first_layer, r.is_last_layer) for r in runners.values()]
        for runner, _, _ in flags:
            runner.is_first_layer = runner.is_last_layer = False
        try:
            original(cls)
        finally:
            for runner, first, last in flags:
                runner.is_first_layer, runner.is_last_layer = first, last
        if flags:
            gc.collect()

    _CudagraphGlobalRecord.create_cudagraphs = classmethod(create_cudagraphs)
    _CudagraphGlobalRecord._lumen_collects_once = True


def _ep_overlap_layer_order(num_layers: int, num_microbatches: int) -> list[int]:
    """TE ``_order`` for combined 1F1B with one layer per chunk (PP=1).

    Combined 1F1B runs microbatch 0 forward alone, then pairs layer k's forward
    of microbatch i+1 with layer N-1-k's backward of microbatch i (forward
    first), then the last backward alone.
    """
    order = list(range(1, num_layers + 1))
    for _ in range(num_microbatches - 1):
        for k in range(num_layers):
            order += [k + 1, -(num_layers - k)]
    order += [-(num_layers - k) for k in range(num_layers)]
    return order


def enable_te_attention_graphs_with_ep_overlap() -> None:
    """TE attention graphs under ``--overlap-moe-expert-parallel-comm`` (Megatron-LM 0.15).

    Megatron-LM 0.15 captures TE graphs in the plain 1F1B order and replays
    them only from ``TransformerLayer.__call__``. Combined 1F1B calls
    ``_forward_attention`` directly and interleaves layers of two microbatches,
    so the graphs are never replayed, and their shared memory pool would not be
    safe if they were. This captures one graph per (layer, microbatch) in the
    combined 1F1B layer order and replays them from ``_forward_attention``.
    Megatron Core 0.17 does the same natively.
    """
    try:
        from megatron.core.transformer import cuda_graphs as cg
    except ImportError:
        return
    if not getattr(cg, "HAVE_TE_GRAPHS", False) or hasattr(
        cg, "get_overlap_moe_expert_parallel_comm_order"
    ):
        return
    helper_cls = cg.TECudaGraphHelper
    if getattr(helper_cls, "_lumen_ep_overlap_graphs", False):
        return

    from megatron.core.transformer.module import GraphableMegatronModule
    from megatron.core.transformer.transformer_layer import TransformerLayer

    orig_create = helper_cls.create_cudagraphs

    def create_cudagraphs(self):
        if not getattr(self.config, "overlap_moe_expert_parallel_comm", False):
            return orig_create(self)
        from megatron.core.num_microbatches_calculator import get_num_microbatches
        from megatron.core.transformer.identity_op import IdentityOp
        from megatron.training import print_rank_0

        assert len(self.callables_per_chunk) == 1, "EP-overlap TE graphs support PP=1 only"
        chunk = self.chunks_with_decoder[0]
        layers = self.flattened_callables
        num_layers, num_mb = len(layers), get_num_microbatches()

        rotary = None
        sample_args, sample_kwargs = [], []
        for layer in layers:
            for _ in range(num_mb):
                static = layer.get_layer_static_inputs(self.seq_length, self.micro_batch_size)
                hidden = static.pop("hidden_states")
                sample_args.append((hidden,))
                if getattr(chunk, "position_embedding_type", None) == "rope" and not isinstance(
                    layer.self_attention, IdentityOp
                ):
                    if rotary is None:
                        seq_len = chunk.rotary_pos_emb.get_rotary_seq_len(
                            None, chunk.decoder, hidden, self.config, None
                        )
                        rotary = chunk.rotary_pos_emb(seq_len)
                    static["rotary_pos_emb"] = rotary
                sample_kwargs.append(static)

        start = self._start_capturing()
        graphs = cg.make_graphed_callables(
            tuple(layers),
            sample_args,
            num_warmup_iters=3,
            allow_unused_input=True,
            sample_kwargs=sample_kwargs,
            fp8_enabled=False,
            _order=_ep_overlap_layer_order(num_layers, num_mb),
            _num_layers_per_chunk=[1] * num_layers,
            _reuse_graph_input_output_buffers=True,
        )
        for k, layer in enumerate(layers):
            layer.cuda_graphs = [graphs[k * num_mb + j] for j in range(num_mb)]
        self._finish_capturing(start)
        print_rank_0(
            f"CUDA graph (transformer_engine, attn scope, EP overlap): "
            f"{num_layers} layers x {num_mb} microbatches captured"
        )

    orig_forward_attention = TransformerLayer._forward_attention

    def _forward_attention(self, *args, **kwargs):
        if not (self.training and getattr(self, "cuda_graphs", None)) or cg.is_graph_capturing():
            return orig_forward_attention(self, *args, **kwargs)
        for key in ("rotary_pos_cos", "rotary_pos_sin", "packed_seq_params",
                    "sequence_len_offset", "inference_context"):
            assert kwargs.pop(key, None) is None, f"TE attention graph cannot take {key}"
        out = GraphableMegatronModule._te_cuda_graph_replay(self, *args, **kwargs)
        return out[0], (out[1] if len(out) > 1 else None)

    helper_cls.create_cudagraphs = create_cudagraphs
    TransformerLayer._forward_attention = _forward_attention
    helper_cls._lumen_ep_overlap_graphs = True


def enable_attention_cuda_graphs(model, config) -> int:
    """Turn Megatron's local CUDA graphs into attention-only graphs.

    Returns the number of attention modules that now replay CUDA graphs.
    """
    from megatron.core.transformer.identity_op import IdentityOp
    from megatron.core.transformer.transformer_layer import TransformerLayer
    from megatron.training import print_rank_0

    layers = [m for m in model.modules() if isinstance(m, TransformerLayer)]
    for layer in layers:
        if "cudagraph_manager" in layer._modules:
            del layer.cudagraph_manager

    _keep_graph_buffers_private()
    _collect_garbage_once_at_capture()
    ep_overlap = getattr(config, "overlap_moe_expert_parallel_comm", False)

    graphed = 0
    for layer in layers:
        attn = layer.self_attention
        if isinstance(attn, IdentityOp):
            continue
        manager = _new_manager(config)
        if ep_overlap:
            _group_mempools_at_capture(manager)
        attn.cudagraph_manager = manager
        # A weakref keeps the layer out of attn._modules (no reference cycle).
        attn._cuda_graph_layer_ref = weakref.ref(layer)
        attn.__class__ = _graphed_class(type(attn))
        graphed += 1

    print_rank_0(
        f"CUDA graph (local, attn scope): {graphed} attention modules graphed; "
        f"layer-level managers removed from {len(layers)} layers (MoE stays eager)"
    )
    return graphed
