# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Benchmark GLM-5.3 sparse MLA 576/512 fwd+bwd: dedicated Triton vs AITER vs torch-fp32.

Usage (inside the ROCm container)::

    python tests/perf/bench_glm53_sparse_mla.py --tokens 4096 --topk 2048
    # TP2/CP4 recipe shape (rank-local Q 17408 x 32 heads, full KV 69632)
    python tests/perf/bench_glm53_sparse_mla.py --tokens 17408 --kv-tokens 69632 \\
        --heads 32 --topk 2048 --backends triton --sweep

Reports per-backend forward and backward time (ms) and peak allocated memory.
The dedicated kernel's default tile config lives in
``atomrl.lumen.kernels.glm53.sparse_mla_triton.BWD_CONFIG``; ``--sweep`` scans
BLOCK_H/BLOCK_K/num_warps for the backward pass.
"""

from __future__ import annotations

import argparse
import itertools
import time

import torch
from atomrl.lumen.kernels.glm53 import sparse_mla_triton as M
from atomrl.lumen.kernels.glm53.sparse_mla import sparse_mla_576_512


def _make(n, k, h, nkv, device="cuda"):
    """Causal random top-k: query i sits at global position ~ (i+.5)*nkv/n and picks
    ``min(pos+1, k)`` visible kv rows (with replacement; fine for timing)."""
    g = torch.Generator(device=device).manual_seed(0)
    kv = torch.randn(nkv, 576, device=device, generator=g).bfloat16()
    q = (torch.randn(n, h, 576, device=device, generator=g) * 0.5).bfloat16()
    do = torch.randn(n, h, 512, device=device, generator=g).bfloat16()
    pos = ((torch.arange(n, device=device) + 0.5) * nkv / n).long()
    vis = pos + 1
    idx = (torch.rand(n, k, device=device, generator=g) * vis[:, None]).long()
    ar = torch.arange(k, device=device)[None, :]
    idx = torch.where((vis <= k)[:, None], torch.where(ar < vis[:, None], ar, -1), idx)
    return q, kv, do, idx.int()


def _time(fn, iters):
    fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / iters * 1e3


def bench_backend(name, q, kv, do, idx, scale, iters):
    qq = q.detach().requires_grad_()
    kk = kv.detach().requires_grad_()

    def fwd():
        if name == "triton":
            return M.sparse_mla_576_512_triton(qq, kk, idx, scale)
        return sparse_mla_576_512(qq, kk, idx, scale, name)

    def fwd_bwd():
        out = fwd()
        out.backward(do)

    fwd_ms = _time(lambda: fwd().detach(), iters)
    total_ms = _time(fwd_bwd, iters)
    torch.cuda.reset_peak_memory_stats()
    fwd_bwd()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 2**30
    return fwd_ms, total_ms - fwd_ms, peak


def sweep(q, kv, do, idx, scale, iters):
    o32, lse = M.sparse_mla_fwd(q, kv, idx, scale)
    res = []
    h = q.shape[1]
    for bh, bk, nw in itertools.product([32, 64, 128], [16, 32, 64], [4, 8]):
        if bh < h:  # backward requires BLOCK_H >= H (see sparse_mla_bwd)
            continue
        cfg = {"BLOCK_H": bh, "BLOCK_K": bk, "num_warps": nw, "num_stages": 1}
        try:
            t = _time(
                lambda cfg=cfg: M.sparse_mla_bwd(q, kv, do, o32, idx, lse, scale, cfg),
                iters,
            )
        except Exception as e:  # noqa: BLE001 - a config may not fit LDS/registers
            print(f"  BH={bh:3d} BK={bk:3d} nw={nw}: failed ({type(e).__name__})")
            continue
        res.append((t, cfg))
        print(f"  BH={bh:3d} BK={bk:3d} nw={nw}: bwd {t:7.2f} ms")
    res.sort(key=lambda r: r[0])
    print("  best:", res[0][1], f"{res[0][0]:.2f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tokens", type=int, default=4096, help="query tokens N (per CP rank)"
    )
    ap.add_argument(
        "--kv-tokens",
        type=int,
        default=0,
        help="KV rows (default: = tokens); CP4 recipe: 69632",
    )
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--heads", type=int, default=64)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--scale", type=float, default=1.0 / 16)
    ap.add_argument("--backends", default="triton,aiter")
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()

    nkv = args.kv_tokens or args.tokens
    q, kv, do, idx = _make(args.tokens, args.topk, args.heads, nkv)
    print(f"N={args.tokens} H={args.heads} K={args.topk} Nkv={nkv} bf16")
    print(f"{'backend':10s} {'fwd ms':>8s} {'bwd ms':>8s} {'peak GiB':>9s}")
    for name in args.backends.split(","):
        fwd_ms, bwd_ms, peak = bench_backend(
            name, q, kv, do, idx, args.scale, args.iters
        )
        print(f"{name:10s} {fwd_ms:8.2f} {bwd_ms:8.2f} {peak:9.2f}")
    if args.sweep:
        print("triton backward sweep:")
        sweep(q, kv, do, idx, args.scale, args.iters)


if __name__ == "__main__":
    main()
