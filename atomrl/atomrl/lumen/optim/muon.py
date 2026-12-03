# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Muon with optional per-head splitting ("Muon Split").

Muon orthogonalizes the momentum of each 2-D weight with a Newton-Schulz
iteration.  Muon Split (GLM-5 technical report, arXiv 2602.15763) applies the
orthogonalization to each attention head's slice of an MLA up-projection
independently, so that heads update at different scales.

A parameter is described by ``(n_heads, sizes)``:

* ``n_heads=1, sizes=None``: plain Muon on the whole matrix.
* ``sizes=(s0, s1, ...)``: the rows are laid out as ``n_heads`` consecutive
  head blocks, each made of parts of ``s0, s1, ...`` rows.  Every part of every
  head is orthogonalized as its own matrix.  Heads are contiguous row ranges,
  so a column-parallel shard along heads holds whole heads and the
  orthogonalization needs no communication.

The math is pure torch (fp32 inside Newton-Schulz) so it runs on CPU and can be
tested without the Megatron or AITER stack.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch

# Quintic Newton-Schulz coefficients used by Keller Jordan's Muon.
NS_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)


def newton_schulz(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate ``U V^T`` of ``g = U S V^T`` for the last two dims (batched).

    The iteration runs in fp32 and returns the input dtype.  For a matrix with
    more rows than columns the transpose is iterated so the Gram matrix is the
    smaller one.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    x = g.float()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.transpose(-2, -1)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    a, b, c = NS_COEFFS
    for _ in range(steps):
        gram = x @ x.transpose(-2, -1)
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    if transposed:
        x = x.transpose(-2, -1)
    return x.to(g.dtype)


def spectral_scale(rows: int, cols: int) -> float:
    """Muon's "spectral" scale: ``sqrt(max(1, rows / cols))``.

    TODO(verify): taken from the Muon reference; confirm it matches the
    ``emerging_optimizers`` ``get_muon_scale_factor(mode="spectral")`` used by
    Megatron before comparing learning rates across the two implementations.
    """
    return max(1.0, rows / cols) ** 0.5


def orthogonalize(
    update: torch.Tensor,
    n_heads: int = 1,
    sizes: Sequence[int] | None = None,
    steps: int = 5,
) -> torch.Tensor:
    """Muon update of a 2-D ``update`` with optional per-head splitting.

    ``update`` is ``[rows, cols]`` with ``rows == n_heads * sum(sizes)`` when
    ``sizes`` is given, else any ``rows``.  Returns a tensor of the same shape
    and dtype.
    """
    if update.dim() != 2:
        raise ValueError(f"expected a 2-D update, got shape {tuple(update.shape)}")
    rows, cols = update.shape
    if sizes is None:
        if n_heads != 1:
            raise ValueError("n_heads > 1 requires sizes (the per-head row layout)")
        return (spectral_scale(rows, cols) * newton_schulz(update, steps)).to(
            update.dtype
        )

    sizes = tuple(int(s) for s in sizes)
    if n_heads < 1 or any(s < 1 for s in sizes):
        raise ValueError(f"invalid layout n_heads={n_heads} sizes={sizes}")
    if rows != n_heads * sum(sizes):
        raise ValueError(
            f"rows {rows} != n_heads * sum(sizes) = {n_heads} * {sum(sizes)}"
        )
    blocks = update.reshape(n_heads, sum(sizes), cols)
    outs = []
    for part, s in zip(blocks.split(list(sizes), dim=1), sizes):
        # part: [n_heads, s, cols]; newton_schulz batches over the head dim
        outs.append(spectral_scale(s, cols) * newton_schulz(part, steps))
    return torch.cat(outs, dim=1).reshape(rows, cols).to(update.dtype)


class Muon(torch.optim.Optimizer):
    """Muon for 2-D parameters, with a per-group head layout.

    Each param group carries ``n_heads`` and ``sizes`` (see module docstring).
    Momentum follows the usual Muon form ``buf = beta * buf + g``; the update is
    the orthogonalized momentum (Nesterov-style lookahead optional).  Weight
    decay is decoupled.
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 2e-4,
        momentum: float = 0.95,
        nesterov: bool = False,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
    ) -> None:
        if lr < 0 or not 0 <= momentum < 1:
            raise ValueError(f"invalid lr={lr} or momentum={momentum}")
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "nesterov": nesterov,
            "weight_decay": weight_decay,
            "ns_steps": ns_steps,
            "n_heads": 1,
            "sizes": None,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.dim() != 2:
                    raise ValueError(
                        "Muon only handles 2-D parameters; route others to AdamW"
                    )
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                buf = state["momentum_buffer"]
                g = p.grad.float()
                buf.mul_(group["momentum"]).add_(g)
                src = g + group["momentum"] * buf if group["nesterov"] else buf
                upd = orthogonalize(
                    src, group["n_heads"], group["sizes"], group["ns_steps"]
                )
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(upd.to(p.dtype), alpha=-group["lr"])
        return loss


def layout_group(
    params: list, n_heads: int | None, sizes: Sequence[int] | None, **hyper
) -> dict:
    """Param-group dict for ``Muon``.  ``n_heads`` may be None: derived from shape."""
    if sizes is not None:
        rows = params[0].shape[0]
        if n_heads is None:
            n_heads = rows // sum(sizes)
        if any(p.shape[0] != rows for p in params):
            raise ValueError(
                "all parameters in one split group must share the row count"
            )
    else:
        n_heads = 1
    return dict(
        params=params,
        n_heads=n_heads,
        sizes=None if sizes is None else tuple(sizes),
        **hyper,
    )
