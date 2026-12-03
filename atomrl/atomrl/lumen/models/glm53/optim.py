# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GLM-5.3 optimizer routing: Muon (optionally Muon Split) for hidden matrices, AdamW for the rest.

Routing, by parameter name (Megatron Lumen layer naming):

* ``linear_q_up_proj.weight``  ``[H*(nope+rope), q_lora]``  -> Muon Split, one block per head
  (``sizes = (q_head_dim,)``).
* ``linear_kv_up_proj.weight`` ``[H*(nope+v), kv_lora]``    -> Muon Split, one block per head
  for W^UK and one for W^UV (``sizes = (nope, v)``).  The two up-projections are
  separate matrices in the paper, so they are orthogonalized separately.
* other 2-D hidden matrices (dense / shared / routed experts, down/out projections,
  ``linear_q_down_proj``, ``linear_kv_down_proj``, ``linear_proj``) -> plain Muon.
* embeddings, output layer, routers (``router`` / ``gate``), norms, biases, and any
  1-D parameter -> AdamW.
* frozen parameters (``requires_grad=False``, e.g. the DSA indexer) -> not optimized.

``split=False`` routes the two up-projections to plain Muon instead (the ablation
of Muon Split).

The routing names are Lumen's, and the head counts come from the parameter shapes
(so TP-sharded weights work unchanged).  The router and embedding exclusions follow
common Muon practice; they are not stated in the GLM-5 report and should be checked
against it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from atomrl.lumen.optim.muon import Muon, layout_group

# substrings of the name, and whole dotted segments (so "gate" does not match "gate_proj")
ADAMW_NAME_KEYS = ("embed", "lm_head", "output_layer", "norm", "bias")
ADAMW_NAME_SEGMENTS = ("router", "gate")


@dataclass(frozen=True)
class GLM53MuonConfig:
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    split: bool = True  # Muon Split on the MLA up-projections
    muon_lr: float = 2e-4
    muon_momentum: float = 0.95
    muon_nesterov: bool = False
    muon_weight_decay: float = 0.0
    ns_steps: int = 5
    adamw_lr: float = 1e-5
    adamw_betas: tuple[float, float] = (0.9, 0.999)
    adamw_eps: float = 1e-8
    adamw_weight_decay: float = 0.0


def route(
    name: str, param: torch.Tensor, cfg: GLM53MuonConfig
) -> tuple[str, tuple[int, ...] | None]:
    """Return ``("muon", sizes)`` or ``("adamw", None)`` for one trainable parameter."""
    segments = name.split(".")
    if (
        param.dim() != 2
        or any(k in name for k in ADAMW_NAME_KEYS)
        or any(seg in ADAMW_NAME_SEGMENTS for seg in segments)
    ):
        return "adamw", None
    if cfg.split and "linear_q_up_proj.weight" in name:
        return "muon", (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim,)
    if cfg.split and "linear_kv_up_proj.weight" in name:
        return "muon", (cfg.qk_nope_head_dim, cfg.v_head_dim)
    return "muon", None


class GLM53Optimizer:
    """Muon + AdamW pair with the GLM-5.3 routing.  ``step`` / ``zero_grad`` drive both."""

    def __init__(self, named_params, cfg: GLM53MuonConfig | None = None) -> None:
        cfg = cfg or GLM53MuonConfig()
        self.cfg = cfg
        muon_groups: dict[tuple, list] = {}
        adamw_params: list = []
        self.routing: dict[str, str] = {}
        for name, p in named_params:
            if not p.requires_grad:
                continue
            kind, sizes = route(name, p, cfg)
            self.routing[name] = kind if sizes is None else f"{kind}-split{sizes}"
            if kind == "adamw":
                adamw_params.append(p)
            else:
                muon_groups.setdefault(sizes, []).append((name, p))

        hyper = {
            "lr": cfg.muon_lr,
            "momentum": cfg.muon_momentum,
            "nesterov": cfg.muon_nesterov,
            "weight_decay": cfg.muon_weight_decay,
            "ns_steps": cfg.ns_steps,
        }
        groups = []
        for sizes, items in muon_groups.items():
            params = [p for _, p in items]
            if sizes is None:
                # plain Muon: each matrix is orthogonalized whole, one group is enough
                groups.append(layout_group(params, None, None, **hyper))
            else:
                # head count comes from each shape (TP shards differ): one group per param
                groups.extend(layout_group([p], None, sizes, **hyper) for p in params)
        self.muon = Muon(groups, lr=cfg.muon_lr) if groups else None
        # torch.optim.AdamW also rejects an empty parameter list
        self.adamw = (
            torch.optim.AdamW(
                adamw_params,
                lr=cfg.adamw_lr,
                betas=cfg.adamw_betas,
                eps=cfg.adamw_eps,
                weight_decay=cfg.adamw_weight_decay,
            )
            if adamw_params
            else None
        )

    @torch.no_grad()
    def step(self):
        if self.muon is not None:
            self.muon.step()
        if self.adamw is not None:
            self.adamw.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def named_routing_summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for v in self.routing.values():
            out[v] = out.get(v, 0) + 1
        return out
