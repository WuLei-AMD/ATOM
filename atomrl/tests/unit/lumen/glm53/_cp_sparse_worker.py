# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""torchrun worker for ``test_sparse_mla_cp.py`` (CP sparse MLA vs single-rank reference).

Every rank builds the same global problem, runs the single-rank fp32 reference on the
whole sequence, then runs the CP op on its own query/KV shard and compares output,
dQ and the (reduce-scattered) dKV with the matching slices of the reference.
"""

from __future__ import annotations

import sys

import torch
import torch.distributed as dist
from atomrl.lumen.kernels.glm53.sparse_mla import sparse_mla_576_512
from atomrl.lumen.kernels.glm53.sparse_mla_cp import sparse_mla_576_512_cp
from atomrl.lumen.ops.glm53.cp import cp_local_positions

H, K, B, S_LOCAL = 8, 96, 2, 64
SCALE = 1.0 / 16.0


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12)).item()


def make_global(cp_size, device):
    g = torch.Generator(device=device).manual_seed(1234)
    s = cp_size * S_LOCAL
    q = torch.randn(B, s, H, 576, device=device, generator=g) * 0.5
    kv = torch.randn(B, s, 576, device=device, generator=g)
    do = torch.randn(B, s, H, 512, device=device, generator=g)
    idx = torch.full((B, s, K), -1, dtype=torch.int32, device=device)
    for b in range(B):
        for t in range(s):
            n = min(t + 1, K)
            idx[b, t, :n] = torch.randperm(t + 1, device=device, generator=g)[:n].int()
    return q, kv, do, idx


def reference(q, kv, do, idx):
    """Single-rank fp32 sparse MLA on the whole sequence (per-sample offsets)."""
    b, s = kv.shape[:2]
    qq = q.reshape(b * s, H, 576).detach().requires_grad_()
    kk = kv.reshape(b * s, 576).detach().requires_grad_()
    off = (torch.arange(b, device=q.device, dtype=torch.int32) * s).view(b, 1, 1)
    flat = torch.where(idx >= 0, idx + off, idx).reshape(b * s, -1)
    o = sparse_mla_576_512(qq, kk, flat, SCALE, "torch")
    o.backward(do.reshape(b * s, H, 512))
    return (
        o.detach().view(b, s, H, 512),
        qq.grad.view(b, s, H, 576),
        kk.grad.view(b, s, 576),
    )


def main() -> int:
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    dev = "cuda"
    group = dist.group.WORLD
    q, kv, do, idx = make_global(world, dev)
    o_ref, dq_ref, dkv_ref = reference(q, kv, do, idx)

    failures = []
    cases = [
        ("zigzag", "triton", torch.float32, 1e-5),
        ("contiguous", "triton", torch.float32, 1e-5),
        ("zigzag", "triton", torch.bfloat16, 1.5e-2),
        ("zigzag", "torch", torch.float32, 1e-5),
    ]
    for layout, backend, dtype, tol in cases:
        pos = cp_local_positions(S_LOCAL, world, rank, layout, dev)
        ql = q[:, pos].to(dtype).reshape(B * S_LOCAL, H, 576).detach().requires_grad_()
        kvl = kv[:, pos].to(dtype).detach().requires_grad_()
        out = sparse_mla_576_512_cp(ql, kvl, idx[:, pos], SCALE, group, layout, backend)
        out.backward(do[:, pos].to(dtype).reshape(B * S_LOCAL, H, 512))
        errs = {
            "out": rel(out.detach().view(B, S_LOCAL, H, 512), o_ref[:, pos]),
            "dq": rel(ql.grad.view(B, S_LOCAL, H, 576), dq_ref[:, pos]),
            "dkv": rel(kvl.grad, dkv_ref[:, pos]),
        }
        ok = all(e < tol for e in errs.values())
        tag = f"{layout}/{backend}/{str(dtype).split('.')[-1]}"
        if rank == 0:
            print(
                f"CP_SPARSE {tag}: "
                + " ".join(f"{k}={v:.2e}" for k, v in errs.items())
                + f" tol={tol:.0e} {'OK' if ok else 'FAIL'}",
                flush=True,
            )
        if not ok:
            failures.append(tag)
    # the fully masked query must give exactly zero output and dq on its owner
    # fully masked query (batch 0, position 3): exactly zero output / dq on its owner.
    # All ranks must take part (collectives), only the owner checks.
    pos = cp_local_positions(S_LOCAL, world, rank, "zigzag", dev)
    ql = q[:, pos].reshape(B * S_LOCAL, H, 576).detach().requires_grad_()
    kvl = kv[:, pos].detach().requires_grad_()
    idx_m = idx.clone()
    idx_m[0, 3] = -1
    out = sparse_mla_576_512_cp(
        ql, kvl, idx_m[:, pos], SCALE, group, "zigzag", "triton"
    )
    out.sum().backward()
    hit = (pos == 3).nonzero()
    if hit.numel():
        r = int(hit[0, 0])  # batch 0 row of the fully masked query
        if out[r].abs().max().item() != 0.0 or ql.grad[r].abs().max().item() != 0.0:
            failures.append("masked-query")
    flag = torch.tensor([len(failures)], device=dev)
    dist.all_reduce(flag)
    dist.destroy_process_group()
    if flag.item() and rank == 0:
        print("CP_SPARSE FAIL", failures, flush=True)
    elif rank == 0:
        print("CP_SPARSE PASS", flush=True)
    return int(flag.item() > 0)


if __name__ == "__main__":
    sys.exit(main())
