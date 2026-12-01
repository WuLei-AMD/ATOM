#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""M0: cut zai-org/GLM-5.3 to its first 22 layers and dequantize to BF16.

Keeps contiguous layers 0-21, embed_tokens, final norm and lm_head, using the
original HF tensor names. Block-FP8 (E4M3, 128x128 blocks with F32
``weight_scale_inv``) tensors are dequantized to BF16; all other tensors are
copied with their stored dtype.

Pipeline is streaming: each source shard is downloaded, converted and then
deleted, so peak disk usage is roughly the BF16 output plus a few source shards.

Pure numpy + stdlib on purpose: runs on the host without torch.

Usage:
    python cut_22layer.py --src ~/glm53_work/src --out ~/glm53_work/out
    python cut_22layer.py --audit-only --out ~/glm53_work/out
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field

import numpy as np

HF_REPO = "zai-org/GLM-5.3"
HF_BASE = f"https://huggingface.co/{HF_REPO}/resolve/main/"
KEEP_LAYERS = 22
LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")
SCALE_SUFFIX = "_scale_inv"
BLOCK = 128
CONFIG_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "model.safetensors.index.json",
]

# Shapes from the issue's architecture table (per-tensor, HF layout [out, in]).
EXPECTED_SHAPES = {
    "model.embed_tokens.weight": (154880, 6144),
    "lm_head.weight": (154880, 6144),
    "model.norm.weight": (6144,),
    "self_attn.q_a_proj.weight": (2048, 6144),
    "self_attn.q_b_proj.weight": (16384, 2048),
    "self_attn.kv_a_proj_with_mqa.weight": (576, 6144),
    "self_attn.kv_b_proj.weight": (28672, 512),
    "self_attn.o_proj.weight": (6144, 16384),
    "self_attn.indexer.wq_b.weight": (4096, 2048),
    "self_attn.indexer.wk.weight": (128, 6144),
    "self_attn.indexer.weights_proj.weight": (32, 6144),
    "mlp.gate.weight": (256, 6144),
    "mlp.gate.e_score_correction_bias": (256,),
    "mlp.gate_proj.weight": (12288, 6144),  # dense layers 0-2
    "mlp.down_proj.weight": (6144, 12288),
    "mlp.shared_experts.gate_proj.weight": (2048, 6144),
    "mlp.shared_experts.up_proj.weight": (2048, 6144),
    "mlp.shared_experts.down_proj.weight": (6144, 2048),
    "mlp.experts.gate_proj.weight": (2048, 6144),
    "mlp.experts.up_proj.weight": (2048, 6144),
    "mlp.experts.down_proj.weight": (6144, 2048),
}


# ---------------------------------------------------------------------------
# FP8 / BF16 numerics
# ---------------------------------------------------------------------------


def e4m3fn_lut() -> np.ndarray:
    """Decode table for OCP E4M3FN (bias 7, no inf, NaN = S.1111.111)."""
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if b & 0x80 else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0xF and m == 0x7:
            v = np.nan
        elif e == 0:
            v = (m / 8.0) * 2.0 ** (1 - 7)
        else:
            v = (1.0 + m / 8.0) * 2.0 ** (e - 7)
        lut[b] = sign * v
    return lut


LUT = e4m3fn_lut()


def dequant_fp8_block(
    w_u8: np.ndarray, scale: np.ndarray, block: int = BLOCK
) -> np.ndarray:
    """[out,in] E4M3 bytes + [ceil(out/b), ceil(in/b)] scales -> float32."""
    out_dim, in_dim = w_u8.shape
    exp_scale = (-(-out_dim // block), -(-in_dim // block))
    if tuple(scale.shape) != exp_scale:
        raise ValueError(
            f"scale shape {scale.shape} != expected {exp_scale} for weight {w_u8.shape}"
        )
    w = LUT[w_u8]
    s = np.repeat(np.repeat(scale.astype(np.float32), block, axis=0), block, axis=1)
    out = w * s[:out_dim, :in_dim]
    if not np.isfinite(out).all():
        raise ValueError("non-finite values after FP8 dequantization")
    return out


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> bfloat16 bit pattern (uint16)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding = ((u >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    return ((u + rounding) >> np.uint32(16)).astype(np.uint16)


# ---------------------------------------------------------------------------
# Safetensors (minimal reader/writer)
# ---------------------------------------------------------------------------

_NP_DTYPE = {"BF16": np.uint16, "F32": np.float32, "F8_E4M3": np.uint8}
_ITEMSIZE = {"BF16": 2, "F32": 4, "F8_E4M3": 1}


def read_safetensors_header(path: str) -> tuple[int, dict]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return 8 + n, header


def check_shard_integrity(path: str) -> None:
    """Header must parse and every tensor must fit inside the file."""
    base, header = read_safetensors_header(path)
    size = os.path.getsize(path)
    end = max((v["data_offsets"][1] for v in header.values()), default=0)
    if base + end != size:
        raise ValueError(f"{path}: size {size} != header-implied {base + end}")


def tensor_nbytes(info: dict) -> int:
    n = 1
    for d in info["shape"]:
        n *= d
    return n * _ITEMSIZE[info["dtype"]]


def write_safetensors(path: str, tensors: list[tuple[str, str, tuple, bytes]]) -> None:
    header: dict = {}
    off = 0
    for name, dt, shape, buf in tensors:
        header[name] = {
            "dtype": dt,
            "shape": list(shape),
            "data_offsets": [off, off + len(buf)],
        }
        off += len(buf)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, _, _, buf in tensors:
            f.write(buf)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def layer_of(name: str) -> int | None:
    m = LAYER_RE.match(name)
    return int(m.group(1)) if m else None


def is_kept(name: str) -> bool:
    lay = layer_of(name)
    return lay is None or lay < KEEP_LAYERS


def scale_name(weight_name: str) -> str:
    return weight_name + SCALE_SUFFIX


def kept_weight_names(weight_map: dict[str, str]) -> dict[str, str]:
    """Drop layers >= 22 and the scale tensors (consumed during conversion)."""
    return {
        k: v
        for k, v in weight_map.items()
        if is_kept(k) and not k.endswith(SCALE_SUFFIX)
    }


# ---------------------------------------------------------------------------
# Conversion of one shard
# ---------------------------------------------------------------------------


@dataclass
class ShardStats:
    shard: str
    n_tensors: int = 0
    n_dequant: int = 0
    n_copied: int = 0
    dtypes: dict = field(default_factory=dict)


def convert_shard(src: str, dst: str, names: list[str]) -> ShardStats:
    base, header = read_safetensors_header(src)
    raw = np.memmap(src, mode="r", dtype=np.uint8)
    stats = ShardStats(shard=os.path.basename(src))
    out: list[tuple[str, str, tuple, bytes]] = []

    def view(name: str) -> np.ndarray:
        info = header[name]
        s, e = info["data_offsets"]
        arr = np.asarray(raw[base + s : base + e])
        return arr.view(_NP_DTYPE[info["dtype"]]).reshape(info["shape"])

    for name in sorted(names):
        info = header[name]
        stats.n_tensors += 1
        if info["dtype"] == "F8_E4M3":
            scale = view(scale_name(name))
            w = dequant_fp8_block(view(name), scale)
            bits = f32_to_bf16_bits(w)
            out.append((name, "BF16", tuple(info["shape"]), bits.tobytes()))
            stats.n_dequant += 1
            stats.dtypes["BF16(dequant)"] = stats.dtypes.get("BF16(dequant)", 0) + 1
        else:
            s, e = info["data_offsets"]
            out.append(
                (
                    name,
                    info["dtype"],
                    tuple(info["shape"]),
                    bytes(raw[base + s : base + e]),
                )
            )
            stats.n_copied += 1
            stats.dtypes[info["dtype"]] = stats.dtypes.get(info["dtype"], 0) + 1

    # Every FP8 weight must have had its scale, and no scale may be orphaned.
    fp8_names = {n for n in names if header[n]["dtype"] == "F8_E4M3"}
    for n in fp8_names:
        if scale_name(n) not in header:
            raise ValueError(f"{src}: missing scale for {n}")

    write_safetensors(dst, out)
    return stats


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def remote_sha256(filename: str) -> str | None:
    """HF exposes the LFS sha256 as x-linked-etag on the resolve redirect."""
    out = subprocess.run(
        ["curl", "-sIL", "-m", "60", HF_BASE + filename],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    etag = None
    for line in out.splitlines():
        if line.lower().startswith("x-linked-etag:"):
            etag = line.split(":", 1)[1].strip().strip('"')
    return etag


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(filename: str, dst_dir: str, retries: int = 5) -> str:
    path = os.path.join(dst_dir, filename)
    expected = remote_sha256(filename) if filename.endswith(".safetensors") else None
    for attempt in range(1, retries + 1):
        if not os.path.exists(path) or (expected and sha256_file(path) != expected):
            subprocess.run(
                [
                    "curl",
                    "-sL",
                    "-C",
                    "-",
                    "--retry",
                    "3",
                    "--retry-delay",
                    "5",
                    "-o",
                    path,
                    HF_BASE + filename,
                ],
                check=True,
            )
        if expected is None:
            return path
        got = sha256_file(path)
        if got == expected:
            return path
        print(
            f"[download] {filename} sha256 mismatch (attempt {attempt}); retrying",
            flush=True,
        )
        os.remove(path)
    raise RuntimeError(f"failed to download {filename} with matching sha256")


# ---------------------------------------------------------------------------
# Config / index
# ---------------------------------------------------------------------------


def rewrite_config(cfg: dict) -> dict:
    cfg = dict(cfg)
    cfg["num_hidden_layers"] = KEEP_LAYERS
    cfg["num_nextn_predict_layers"] = 0
    for key in ("mlp_layer_types", "indexer_types", "layer_types"):
        if isinstance(cfg.get(key), list):
            cfg[key] = cfg[key][:KEEP_LAYERS]
    cfg.pop("quantization_config", None)
    cfg["dtype"] = "bfloat16"
    return cfg


def write_index(out_dir: str, tensor_files: dict[str, str]) -> None:
    total = 0
    weight_map = {}
    for shard in sorted(set(tensor_files.values())):
        _base, header = read_safetensors_header(os.path.join(out_dir, shard))
        for name, info in header.items():
            total += tensor_nbytes(info)
            weight_map[name] = shard
    index = {
        "metadata": {"total_size": total},
        "weight_map": dict(sorted(weight_map.items())),
    }
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f, indent=2)


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


def _read_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def audit(out_dir: str, cfg: dict | None = None) -> dict:
    cfg = cfg or _read_json(os.path.join(out_dir, "config.json"))
    index = _read_json(os.path.join(out_dir, "model.safetensors.index.json"))
    wmap: dict[str, str] = index["weight_map"]
    problems: list[str] = []

    # 1. Layer count and no MTP / no layer >= 22.
    layers = sorted({layer_of(k) for k in wmap if layer_of(k) is not None})
    if layers != list(range(KEEP_LAYERS)):
        problems.append(f"layers present {layers[:3]}..{layers[-3:]} != 0..21")
    if any(
        k.startswith("model.layers.78")
        or "nextn" in k
        or "shared_head" in k
        or "eh_proj" in k
        for k in wmap
    ):
        problems.append("MTP tensors present")

    # 2. Indexer presence must follow config indexer_types.
    types = cfg["indexer_types"][:KEEP_LAYERS]
    for i, t in enumerate(types):
        has = f"model.layers.{i}.self_attn.indexer.wk.weight" in wmap
        if (t == "full") != has:
            problems.append(f"layer {i}: indexer_types={t} but indexer present={has}")

    # 3. MLP type must follow mlp_layer_types.
    for i, t in enumerate(cfg["mlp_layer_types"][:KEEP_LAYERS]):
        dense = f"model.layers.{i}.mlp.gate_proj.weight" in wmap
        router = f"model.layers.{i}.mlp.gate.weight" in wmap
        if (t == "dense") != dense or (t == "sparse") != router:
            problems.append(
                f"layer {i}: mlp_layer_types={t} dense={dense} router={router}"
            )

    # 4. Expert counts: 256 routed experts x 3 projections per MoE layer.
    for i in range(KEEP_LAYERS):
        if cfg["mlp_layer_types"][i] != "sparse":
            continue
        n = sum(
            1
            for k in wmap
            if k.startswith(f"model.layers.{i}.mlp.experts.") and k.endswith(".weight")
        )
        if n != 256 * 3:
            problems.append(f"layer {i}: routed expert weight count {n} != 768")

    # 5. Shapes for the tensor families listed in the issue.
    shape_by_name: dict[str, tuple] = {}
    dtype_counts: dict[str, int] = {}
    total_params = 0
    for shard in sorted(set(wmap.values())):
        _base, header = read_safetensors_header(os.path.join(out_dir, shard))
        for name, info in header.items():
            total_params += int(np.prod(info["shape"]))
            dtype_counts[info["dtype"]] = dtype_counts.get(info["dtype"], 0) + 1
            shape_by_name[name] = tuple(info["shape"])
            if info["dtype"] == "F8_E4M3" or name.endswith(SCALE_SUFFIX):
                problems.append(f"{name}: FP8 tensor left in output")
    for name, shape in shape_by_name.items():
        tail = re.sub(r"^model\.layers\.\d+\.", "", name)
        tail = re.sub(r"experts\.\d+\.", "experts.", tail)
        if tail in EXPECTED_SHAPES and EXPECTED_SHAPES[tail] != shape:
            problems.append(f"{name}: shape {shape} != {EXPECTED_SHAPES[tail]}")
    for name in ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"):
        if name not in shape_by_name:
            problems.append(f"missing {name}")

    # 6. Every kept layer must have the full attention set.
    attn = [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_a_proj.weight",
        "self_attn.q_a_layernorm.weight",
        "self_attn.q_b_proj.weight",
        "self_attn.kv_a_proj_with_mqa.weight",
        "self_attn.kv_a_layernorm.weight",
        "self_attn.kv_b_proj.weight",
        "self_attn.o_proj.weight",
    ]
    for i in range(KEEP_LAYERS):
        for suffix in attn:
            if f"model.layers.{i}.{suffix}" not in wmap:
                problems.append(f"layer {i}: missing {suffix}")

    return {
        "n_tensors": len(wmap),
        "n_shards": len(set(wmap.values())),
        "total_params": total_params,
        "dtype_counts": dtype_counts,
        "problems": problems,
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--src", default=os.path.expanduser("~/glm53_work/src"))
    ap.add_argument("--out", default=os.path.expanduser("~/glm53_work/out"))
    ap.add_argument(
        "--prefetch", type=int, default=2, help="source shards downloaded ahead"
    )
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.src, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)

    if args.audit_only:
        report = audit(args.out)
        print(json.dumps(report, indent=2))
        sys.exit(1 if report["problems"] else 0)

    for f in CONFIG_FILES:
        download(f, args.src)
    full_index = _read_json(os.path.join(args.src, "model.safetensors.index.json"))
    cfg_full = _read_json(os.path.join(args.src, "config.json"))
    kept = kept_weight_names(full_index["weight_map"])

    # Which source shards are needed, and which tensors to read from each.
    per_shard: dict[str, list[str]] = {}
    for name, shard in kept.items():
        per_shard.setdefault(shard, []).append(name)
    for name, shard in full_index["weight_map"].items():
        if name.endswith(SCALE_SUFFIX) and is_kept(name[: -len(SCALE_SUFFIX)]):
            per_shard.setdefault(shard, [])
    shards = sorted(per_shard)
    print(f"[plan] {len(shards)} source shards, {len(kept)} output tensors", flush=True)

    tensor_files: dict[str, str] = {}
    done_marker = os.path.join(args.out, ".done_shards")
    done: set[str] = set()
    if os.path.exists(done_marker):
        with open(done_marker) as f:
            done = set(f.read().split())

    pool = cf.ThreadPoolExecutor(max_workers=max(1, args.prefetch))
    pending: dict[str, cf.Future] = {}

    def start(shard: str) -> None:
        if shard not in pending and shard not in done:
            pending[shard] = pool.submit(download, shard, args.src)

    for s in shards[: args.prefetch + 1]:
        start(s)

    for idx, shard in enumerate(shards):
        if shard in done:
            print(f"[skip] {shard} already converted", flush=True)
        else:
            t0 = time.time()
            src_path = (
                pending.pop(shard).result()
                if shard in pending
                else download(shard, args.src)
            )
            check_shard_integrity(src_path)
            dst = os.path.join(args.out, shard)
            names = per_shard[shard]
            stats = convert_shard(src_path, dst, names)
            check_shard_integrity(dst)
            os.remove(src_path)
            with open(done_marker, "a") as f:
                f.write(shard + "\n")
            done.add(shard)
            print(
                f"[done {idx + 1}/{len(shards)}] {shard}: {stats.n_tensors} tensors "
                f"({stats.n_dequant} dequant, {stats.n_copied} copied) in {time.time() - t0:.0f}s",
                flush=True,
            )
        for name in per_shard[shard]:
            tensor_files[name] = shard
        for nxt in shards[idx + 1 : idx + 1 + args.prefetch + 1]:
            start(nxt)

    pool.shutdown(wait=True)

    for f in CONFIG_FILES:
        if f == "model.safetensors.index.json":
            continue
        shutil.copy(os.path.join(args.src, f), os.path.join(args.out, f))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(rewrite_config(cfg_full), f, indent=2)
    write_index(args.out, tensor_files)

    report = audit(args.out)
    with open(os.path.join(args.out, "audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    if report["problems"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
