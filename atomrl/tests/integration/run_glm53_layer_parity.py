# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GLM-5.3 single-layer BF16 forward/backward parity (milestone M1).

One GLM-5.3 decoder layer is built from the Lumen Megatron spec, loaded with the
real weights of the 22-layer BF16 checkpoint, and compared with the HF
``transformers`` reference ``GlmMoeDsaDecoderLayer``:

    golden  = HF layer in fp32 (the numerical truth)
    hf_bf16 = HF layer in bf16 (what a plain BF16 implementation achieves)
    lumen   = Lumen Megatron layer in bf16 (system under test)

Compared, for every tensor: layer output, input gradient and the gradient of
EVERY trainable parameter (attention, norms, dense MLP / router / routed
experts / shared expert).  Pass rule per tensor::

    rel_err(lumen, golden) <= max(tol_mult * rel_err(hf_bf16, golden), tol_floor)

i.e. Lumen may not be meaningfully less accurate than a stock BF16 layer.
Discrete decisions are replayed so they cannot dominate the comparison:
DSA top-k indices and MoE expert selection of the golden run are forced on
both bf16 variants.  The Lumen indexer is additionally checked against the
golden selection on its own (top-k overlap) with no forcing.

Context parallelism (``--cp N``, run under torchrun with N ranks): every rank replays
the same golden, runs the Lumen layer on its own sequence shard (``--cp-layout``
zigzag = Megatron batch slicing, or contiguous), the outputs are gathered back to
natural order and the parameter gradients are summed over the CP group in fp32
before the comparison.  Same tolerances as the single-rank run.

Run (single GPU)::

    run_in_container.sh -g 0 -- python tests/integration/run_glm53_layer_parity.py \
        --ckpt /work/out --layer 0 --seq 4096
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    den = b.norm().item()
    num = (a - b).norm().item()
    if den == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return num / den


def init_megatron(seed: int, cp: int = 1) -> None:
    if cp > 1:  # launched by torchrun
        dist.init_process_group("nccl")
        torch.cuda.set_device(dist.get_rank() % torch.cuda.device_count())
    else:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29633")
        dist.init_process_group("nccl", rank=0, world_size=1)
        torch.cuda.set_device(0)
    from megatron.core import parallel_state as ps
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    ps.initialize_model_parallel(1, 1, context_parallel_size=cp)
    model_parallel_cuda_manual_seed(seed)


# --------------------------------------------------------------------------- HF
def build_hf_layer(hf_cfg, layer_idx: int, raw: dict, dtype):
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
        GlmMoeDsaDecoderLayer,
    )

    torch.set_default_dtype(dtype)
    try:
        with torch.device("cuda"):
            layer = GlmMoeDsaDecoderLayer(hf_cfg, layer_idx)
    finally:
        torch.set_default_dtype(torch.float32)
    layer.to(dtype)
    sd: dict[str, torch.Tensor] = {}
    experts = sorted(
        {
            int(k.split(".")[2])
            for k in raw
            if k.startswith("mlp.experts.") and k.split(".")[2].isdigit()
        }
    )
    for k, v in raw.items():
        if k.startswith("mlp.experts."):
            continue
        sd[k] = v
    if experts:
        sd["mlp.experts.gate_up_proj"] = torch.stack(
            [
                torch.cat(
                    [
                        raw[f"mlp.experts.{e}.gate_proj.weight"],
                        raw[f"mlp.experts.{e}.up_proj.weight"],
                    ],
                    0,
                )
                for e in experts
            ]
        )
        sd["mlp.experts.down_proj"] = torch.stack(
            [raw[f"mlp.experts.{e}.down_proj.weight"] for e in experts]
        )
    missing, unexpected = layer.load_state_dict(
        {
            k: v.to(
                "cuda",
                (
                    dtype
                    if v.dtype != torch.float32 or dtype == torch.float32
                    else v.dtype
                ),
            )
            for k, v in sd.items()
        },
        strict=False,
    )
    assert not unexpected, unexpected
    assert not missing, missing
    return layer


def hf_named_to_raw(named: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """HF module tensors (fused experts) -> raw checkpoint naming."""
    out = {}
    for k, v in named.items():
        if k == "mlp.experts.gate_up_proj":
            half = v.shape[1] // 2
            for e in range(v.shape[0]):
                out[f"mlp.experts.{e}.gate_proj.weight"] = v[e, :half]
                out[f"mlp.experts.{e}.up_proj.weight"] = v[e, half:]
        elif k == "mlp.experts.down_proj":
            for e in range(v.shape[0]):
                out[f"mlp.experts.{e}.down_proj.weight"] = v[e]
        else:
            out[k] = v
    return out


class HFRun:
    """One fwd+bwd of an HF layer; optionally records/forces routing and top-k."""

    def __init__(self, layer, layer_idx, dtype):
        self.layer, self.idx, self.dtype = layer, layer_idx, dtype
        self.routing: torch.Tensor | None = None
        self.topk: torch.Tensor | None = None

    def _patch_router(self, force: torch.Tensor | None):
        gate = getattr(self.layer.mlp, "gate", None)
        if gate is None:
            return
        run = self

        def fwd(self_gate, hidden_states):
            hs = hidden_states.view(-1, self_gate.hidden_dim)
            logits = F.linear(hs.float(), self_gate.weight.float())
            scores = logits.sigmoid()
            if force is None:
                for_choice = scores + self_gate.e_score_correction_bias
                idx = torch.topk(for_choice, k=self_gate.top_k, dim=-1, sorted=False)[1]
            else:
                idx = force
            w = scores.gather(1, idx)
            if self_gate.norm_topk_prob:
                w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
            w = w * self_gate.routed_scaling_factor
            run.routing = idx.detach()
            return logits, w, idx

        gate.forward = fwd.__get__(gate, type(gate))

    def run(
        self,
        x,
        dy,
        pos_emb,
        position_ids,
        prev_topk,
        force_topk,
        force_routing,
        grad=True,
    ):
        layer = self.layer
        self._patch_router(force_routing)
        if force_topk is not None and layer.self_attn.indexer is not None:
            layer.self_attn.indexer.forward = lambda *a, **k: force_topk
        x = x.detach().to(self.dtype).requires_grad_(grad)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            out = layer(
                x,
                attention_mask=None,
                position_ids=position_ids,
                position_embeddings=pos_emb,
                prev_topk_indices=prev_topk,
            )
            y, topk = out if isinstance(out, tuple) else (out, None)
        self.topk = topk
        if not grad:
            return y.detach(), None, None
        y.backward(dy.to(self.dtype))
        grads = {n: p.grad for n, p in layer.named_parameters() if p.grad is not None}
        return y.detach(), x.grad.detach(), hf_named_to_raw(grads)


# ------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/work/out")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--backend", default="triton", choices=["triton", "aiter", "torch"])
    ap.add_argument(
        "--dtype",
        default="bf16",
        choices=["bf16", "fp32"],
        help="fp32: exactness gate -- Lumen layer in fp32 (exact torch sparse core, no "
        "bf16 rounding) must equal the HF fp32 golden to --fp32-tol on every tensor",
    )
    ap.add_argument(
        "--fp32-core",
        action="store_true",
        help="debug: fp32 absorption+sparse core in a bf16 layer",
    )
    ap.add_argument("--fp32-tol", type=float, default=5e-5)
    ap.add_argument("--tol-mult", type=float, default=1.5)
    ap.add_argument(
        "--tol-mult-1d",
        type=float,
        default=2.5,
        help="multiplier for 1-D norm-gain gradients: they are sums over all S*B tokens "
        "of elementwise products (heavy cancellation), so even stock bf16 shows 1e-2 "
        "error on them and any two bf16 implementations differ by more than on matrices",
    )
    ap.add_argument("--tol-floor", type=float, default=1e-3)
    ap.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="fwd+bwd repeats per bf16 variant; the median error is used (MoE "
        "combine and cancellation-limited reductions make single runs noisy)",
    )
    ap.add_argument("--grp-median-mult", type=float, default=1.25)
    ap.add_argument("--grp-max-mult", type=float, default=2.0)
    ap.add_argument("--min-topk-overlap", type=float, default=0.95)
    ap.add_argument(
        "--mutate",
        default="none",
        choices=["none", "scale", "rope", "grad_kv_up", "grad_router"],
        help="inject a deliberate bug into the Lumen layer (self-test: must FAIL)",
    )
    ap.add_argument("--out", default=None, help="write JSON report here")
    ap.add_argument(
        "--cp",
        type=int,
        default=1,
        help="context-parallel size (= torchrun world size)",
    )
    ap.add_argument("--cp-layout", default="zigzag", choices=["zigzag", "contiguous"])
    args = ap.parse_args()

    t_start = time.time()
    init_megatron(args.seed, args.cp)
    cp_rank = dist.get_rank() if args.cp > 1 else 0
    if cp_rank != 0:  # one report per run
        import builtins

        builtins.print = lambda *a, **k: None
    from atomrl.lumen.models.glm53.checkpoint.hf_layer_io import (
        HFCheckpointReader,
        load_megatron_layer,
        megatron_to_raw,
    )
    from atomrl.lumen.models.glm53.megatron.index_share import INDEX_SHARE
    from atomrl.lumen.models.glm53.megatron.spec import (
        build_glm53_transformer_block_spec,
        glm53_transformer_config,
    )
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import (
        GlmMoeDsaConfig,
    )
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
        GlmMoeDsaRotaryEmbedding,
    )

    L, S, B = args.layer, args.seq, args.batch
    dev = "cuda"
    reader = HFCheckpointReader(args.ckpt)
    hf_cfg = GlmMoeDsaConfig.from_pretrained(args.ckpt)
    hf_cfg._attn_implementation = "eager"
    if hasattr(hf_cfg, "_experts_implementation"):
        hf_cfg._experts_implementation = "eager"
    indexer_types = hf_cfg.indexer_types
    is_moe = hf_cfg.mlp_layer_types[L] == "sparse"
    is_full = indexer_types[L] == "full"
    print(
        f"== layer {L}: {'MoE' if is_moe else 'dense'}, indexer={indexer_types[L]}, S={S}, B={B}",
        flush=True,
    )

    g = torch.Generator(device="cpu").manual_seed(args.seed)
    tokens = torch.randint(0, hf_cfg.vocab_size, (B * S,), generator=g)
    emb = (
        reader.rows("model.embed_tokens.weight", tokens).view(B, S, -1).to(dev).float()
    )
    dy = torch.randn(B, S, hf_cfg.hidden_size, generator=g).to(dev)

    position_ids = torch.arange(S, device=dev)[None, :].expand(B, -1)
    rope = GlmMoeDsaRotaryEmbedding(hf_cfg, device=dev)

    def pos_emb_for(dtype):
        cos, sin = rope(torch.empty(0, dtype=dtype, device=dev), position_ids)
        return cos, sin

    # ---- golden prefix: realistic layer input + IndexShare selection ----------
    # GLM53_XIN_CACHE: reuse the golden prefix of an earlier run.  The fp32 MoE prefix is
    # not bitwise reproducible (index_add atomics) and some layers are ill-conditioned,
    # so runs that must be compared with each other (e.g. cp=1 vs cp=4) share one x_in.
    cache = os.environ.get("GLM53_XIN_CACHE")
    if cache and os.path.exists(cache):
        c = torch.load(cache, map_location=dev)
        x_in, prev_topk = c["x_in"], c["prev_topk"]
        print(f"   golden prefix loaded from {cache}", flush=True)
    else:
        x_in = prev_topk = None
        if (
            cp_rank == 0
        ):  # under CP only rank 0 runs the prefix, the others get its result
            x = emb
            for li in range(L):
                raw = reader.read_layer(li, dev)
                lay = build_hf_layer(hf_cfg, li, raw, torch.float32)
                del raw
                r = HFRun(lay, li, torch.float32)
                with torch.no_grad():
                    x, _, _ = r.run(
                        x,
                        dy,
                        pos_emb_for(torch.float32),
                        position_ids,
                        prev_topk,
                        None,
                        None,
                        grad=False,
                    )
                prev_topk = r.topk
                del lay, r
                torch.cuda.empty_cache()
                print(
                    f"   prefix layer {li} done ({time.time() - t_start:.0f}s)",
                    flush=True,
                )
            x_in = x.detach().float()
        if args.cp > 1:
            obj = [
                None if x_in is None else x_in.cpu(),
                None if prev_topk is None else prev_topk.cpu(),
            ]
            dist.broadcast_object_list(obj, src=0)
            x_in = obj[0].to(dev)
            prev_topk = None if obj[1] is None else obj[1].to(dev)
        if cache and cp_rank == 0:
            torch.save({"x_in": x_in, "prev_topk": prev_topk}, cache)

    # ---- golden fp32 ----------------------------------------------------------
    raw = reader.read_layer(L, dev)
    gold_layer = build_hf_layer(hf_cfg, L, raw, torch.float32)
    gold = HFRun(gold_layer, L, torch.float32)
    y_g, dx_g, grads_g = gold.run(
        x_in, dy, pos_emb_for(torch.float32), position_ids, prev_topk, None, None
    )
    topk_g = gold.topk  # [B, S, K] (own selection if full, prev if shared)
    routing_g = gold.routing
    if args.cp > 1:
        # discrete decisions of rank 0's golden are the truth for every rank (a near-tie
        # can flip between per-rank golden runs and then rank r would replay another
        # routing than the one rank 0 compares against)
        for t in (topk_g, routing_g):
            if t is not None:
                dist.broadcast(t, src=0)
    assert gold_layer.self_attn.indexer is None or all(
        p.grad is None for p in gold_layer.self_attn.indexer.parameters()
    )
    del gold_layer, gold
    torch.cuda.empty_cache()
    print(f"   golden fp32 done ({time.time() - t_start:.0f}s)", flush=True)

    results: dict[str, dict[str, list[float]]] = {}

    def record(tag, y, dx, grads_raw):
        def add(n, e):
            results.setdefault(n, {}).setdefault(tag, []).append(e)

        add("output", rel_err(y, y_g))
        add("dx", rel_err(dx, dx_g))
        for n, gv in grads_raw.items():
            add(n, rel_err(gv, grads_g[n]))

    if args.dtype == "bf16":
        # ---- HF bf16 --------------------------------------------------------------
        hf_bf = build_hf_layer(hf_cfg, L, raw, torch.bfloat16)
        del raw
        r_bf = HFRun(hf_bf, L, torch.bfloat16)
        for _ in range(args.repeats):
            hf_bf.zero_grad(set_to_none=True)
            y_h, dx_h, grads_h = r_bf.run(
                x_in,
                dy,
                pos_emb_for(torch.bfloat16),
                position_ids,
                prev_topk if not is_full else None,
                topk_g if is_full else None,
                routing_g,
            )
            record("hf_bf16", y_h, dx_h, grads_h)
        del hf_bf, r_bf, grads_h
        torch.cuda.empty_cache()
        print(f"   hf bf16 done ({time.time() - t_start:.0f}s)", flush=True)

    # ---- Lumen ----------------------------------------------------------------
    from atomrl.lumen.models.glm53.megatron.index_share import indexer_source_layers
    from megatron.core.transformer.moe.router_replay import RouterReplayAction
    from megatron.core.transformer.spec_utils import build_module

    cdt = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    cfg = glm53_transformer_config(
        os.path.join(args.ckpt, "config.json"),
        moe_enable_routing_replay=True,
        context_parallel_size=args.cp,
        glm53_cp_layout=args.cp_layout,
        **(
            {}
            if cdt == torch.bfloat16
            else {"bf16": False, "params_dtype": torch.float32}
        ),
    )
    cfg.glm53_sparse_backend = args.backend if cdt == torch.bfloat16 else "torch"
    cfg.glm53_fp32_core = args.fp32_core
    spec = build_glm53_transformer_block_spec(cfg)
    layer = build_module(spec.layer_specs[L], config=cfg, layer_number=L + 1)
    layer.cuda()
    raw = reader.read_layer(L, dev)
    load_megatron_layer(layer, raw)
    del raw
    print(f"   lumen layer built+loaded ({time.time() - t_start:.0f}s)", flush=True)

    att = layer.self_attention
    if args.mutate == "scale":
        att.softmax_scale *= 1.02
    elif args.mutate == "rope":
        att.rope_theta = 1.0e6

    pos = torch.arange(S, device=dev).view(1, S, 1)
    topk_lumen_fmt = torch.where(topk_g.long() <= pos, topk_g.long(), -1).int()
    sbh = lambda t: t.transpose(0, 1).contiguous()
    src = indexer_source_layers(indexer_types)[L]

    from atomrl.lumen.ops.glm53.cp import cp_local_positions, gather_seq_natural

    cp_group = dist.group.WORLD if args.cp > 1 else None
    if args.cp > 1:
        assert S % (2 * args.cp) == 0, "S must be divisible by 2*cp"
        pos_l = cp_local_positions(S // args.cp, args.cp, cp_rank, args.cp_layout, dev)
    else:
        pos_l = torch.arange(S, device=dev)
    topk_local = topk_lumen_fmt[:, pos_l]  # [B, s_local, K] natural global positions
    x_local = sbh(x_in)[pos_l]  # [s_local, B, H]
    dy_local = sbh(dy)[pos_l]
    s_local = pos_l.numel()

    overlap = None
    if is_full:  # natural (unforced) Lumen indexer vs golden selection
        INDEX_SHARE.clear()
        with torch.no_grad():
            layer(x_local.to(cdt), attention_mask=None)
        nat = INDEX_SHARE.get(L)
        ov = []
        for b in range(B):
            for s in range(s_local):
                ref = set(topk_local[b, s].tolist()) - {-1}
                if ref:
                    ov.append(len(set(nat[b, s].tolist()) & ref) / len(ref))
        overlap = sum(ov) / len(ov)
        print(
            f"   lumen indexer top-k overlap with golden: mean={overlap:.4f} min={min(ov):.4f}",
            flush=True,
        )

    params = dict(layer.named_parameters())

    def lumen_once():
        for prm in params.values():
            prm.grad = None
        INDEX_SHARE.clear()
        if is_full:
            INDEX_SHARE.force(L, topk_local)
        else:
            INDEX_SHARE.put(src, topk_local)
        if is_moe:
            rr = layer.mlp.router.router_replay
            rr.clear_indices()
            # HF flattens tokens [b, s]; Megatron flattens [s, b]
            routing_sb = (
                routing_g.view(B, S, -1)[:, pos_l]
                .transpose(0, 1)
                .reshape(s_local * B, -1)
            )
            rr.set_target_indices(routing_sb.long())
            rr.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
        # fresh leaf every repeat (``.to(fp32)`` of an fp32 tensor is not a copy, so a
        # shared leaf would accumulate .grad across repeats)
        xl = x_local.to(cdt).detach().clone().requires_grad_()
        yl = layer(xl, attention_mask=None)[0]
        yl.backward(dy_local.to(cdt))
        if args.mutate == "grad_kv_up":  # backward-only bug: wrong dW for kv_b_proj
            att.linear_kv_up_proj.weight.grad.mul_(0.97)
        elif args.mutate == "grad_router" and is_moe:
            layer.mlp.router.weight.grad.mul_(0.97)
        if args.cp > 1:
            # no-token experts of THIS shard have grad=None (zero); fill them so the CP
            # all-reduce is collective-consistent, then sum the shards' grads in fp32
            for n, p in params.items():
                if p.grad is None and ".indexer." not in n:
                    p.grad = torch.zeros_like(p)
            for n, p in params.items():
                if p.grad is not None:
                    gsum = p.grad.float()
                    dist.all_reduce(gsum, group=cp_group)
                    p.grad = gsum.to(p.dtype)
        grads_l = {n: p.grad for n, p in params.items() if p.grad is not None}
        no_grad = [n for n, p in params.items() if p.grad is None]
        # Frozen indexer: no grad by design.  Experts that received no token get
        # grad=None from the grouped GEMM (== zero); the golden grad must then be
        # exactly zero, otherwise this is a real mismatch.
        unrouted = [n for n in no_grad if ".indexer." not in n]
        for n in unrouted:  # (cp>1: filled above, so empty)
            assert ".experts." in n, f"unexpected param without grad: {n}"
            zeros = torch.zeros_like(params[n])
            for rn in megatron_to_raw({n: zeros}):
                assert (
                    grads_g[rn].abs().max().item() == 0.0
                ), f"{n}: golden grad nonzero, Lumen None"
            grads_l[n] = zeros
        y_full, dx_full = yl.detach(), xl.grad
        if args.cp > 1:
            y_full = gather_seq_natural(y_full, 0, cp_group, args.cp_layout)
            dx_full = gather_seq_natural(dx_full, 0, cp_group, args.cp_layout)
        record(
            "lumen",
            y_full.transpose(0, 1),
            dx_full.transpose(0, 1),
            megatron_to_raw(grads_l),
        )
        return len(unrouted) // 2

    for _ in range(args.repeats):
        n_unrouted = lumen_once()
    print(f"   experts without tokens (zero grad): {n_unrouted}", flush=True)

    # ---- report ---------------------------------------------------------------
    import re
    import statistics

    med = statistics.median

    def group(n):
        return re.sub(r"experts\.\d+\.", "experts.*.", n)

    groups: dict[str, list[str]] = {}
    for n, d in results.items():
        if "lumen" in d:
            groups.setdefault(group(n), []).append(n)

    failures: list[str] = []
    rows = []  # (group, n, lumen, hf, limit, ok)
    if args.dtype == "fp32":
        for gname, names in groups.items():
            el = [med(results[n]["lumen"]) for n in names]
            ok = max(el) <= args.fp32_tol
            rows.append((gname, len(names), max(el), 0.0, args.fp32_tol, ok))
            if not ok:
                failures.append(gname)
        groups = {}
    for gname, names in groups.items():
        el = [med(results[n]["lumen"]) for n in names]
        eh = [med(results[n]["hf_bf16"]) for n in names]
        if len(names) == 1:
            mult = (
                args.tol_mult_1d
                if names[0].endswith("layernorm.weight")
                else args.tol_mult
            )
            limit = max(mult * eh[0], args.tol_floor)
            ok = el[0] <= limit
            rows.append((gname, 1, el[0], eh[0], limit, ok))
            if not ok:
                failures.append(names[0])
        else:  # many sibling tensors (routed experts): compare the distribution
            lim_med = max(args.grp_median_mult * med(eh), args.tol_floor)
            lim_max = max(args.grp_max_mult * max(eh), args.tol_floor)
            ok = med(el) <= lim_med and max(el) <= lim_max
            rows.append(
                (
                    gname + " [median]",
                    len(names),
                    med(el),
                    med(eh),
                    lim_med,
                    med(el) <= lim_med,
                )
            )
            rows.append(
                (
                    gname + " [max]",
                    len(names),
                    max(el),
                    max(eh),
                    lim_max,
                    max(el) <= lim_max,
                )
            )
            if not ok:
                failures.append(gname)

    print(f"\n{'tensor':64s} {'n':>4s} {'lumen':>9s} {'hf_bf16':>9s} {'limit':>9s}  ok")
    for gname, n, el, eh, lim, ok in rows:
        print(
            f"{gname:64s} {n:4d} {el:9.2e} {eh:9.2e} {lim:9.2e}  {'OK' if ok else 'FAIL'}"
        )

    report = {
        "layer": L,
        "seq": S,
        "batch": B,
        "moe": is_moe,
        "indexer": indexer_types[L],
        "backend": args.backend,
        "dtype": args.dtype,
        "repeats": args.repeats,
        "mutate": args.mutate,
        "topk_overlap_unforced": overlap,
        "tol_mult": args.tol_mult,
        "tol_mult_1d": args.tol_mult_1d,
        "tol_floor": args.tol_floor,
        "num_tensors": len(results) - 0,
        "failures": failures,
        "rows": [
            {
                "tensor": r[0],
                "n": r[1],
                "lumen": r[2],
                "hf_bf16": r[3],
                "limit": r[4],
                "ok": r[5],
            }
            for r in rows
        ],
        "all_runs": results,
        "seconds": time.time() - t_start,
    }
    report["cp"], report["cp_layout"] = args.cp, args.cp_layout
    if args.out and cp_rank == 0:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)

    ok = not failures
    if overlap is not None and overlap < args.min_topk_overlap:
        print(f"FAIL: indexer top-k overlap {overlap:.4f} < {args.min_topk_overlap}")
        ok = False
    print(
        f"\nGLM53_LAYER_PARITY[{args.dtype}] {'PASS' if ok else 'FAIL'} layer={L} tensors={len(results)} "
        f"failures={len(failures)} ({time.time() - t_start:.0f}s)"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
