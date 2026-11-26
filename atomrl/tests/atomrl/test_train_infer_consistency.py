# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Train/infer consistency helpers: CPU-only checks, no model or GPU needed.

Run inside the ATOM image: pytest tests/atomrl/test_train_infer_consistency.py
"""

from __future__ import annotations

import importlib
import sys
import types
from contextlib import contextmanager

import pytest
import torch
from atomrl.controller.colocation import create_fused_worker_cls
from atomrl.engine.alignment import import_hooks
from atomrl.engine.inference.atom_ray_server import _weight_sync_session
from atomrl.lumen.config import LumenConfig
from atomrl.lumen.ops.quantize.fp8_blockscale_weight import quantize_weight_fp8_128x128
from atomrl.trainer.rl_trainer import RLTrainer
from atomrl.workers.actor_worker import AtomActorWorker

# ---------------------------------------------------------------- after_import


@pytest.fixture
def clean_finders():
    """Drop any after-import finder a test installed."""
    before = list(sys.meta_path)
    yield
    sys.meta_path[:] = before


def test_after_import_runs_callback_once(tmp_path, monkeypatch, clean_finders):
    (tmp_path / "atomrl_hook_probe_mod.py").write_text("VALUE = 3\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    name = "atomrl_hook_probe_mod"
    seen: list[types.ModuleType] = []
    import_hooks.after_import(name, seen.append)
    try:
        mod = importlib.import_module(name)
        importlib.import_module(name)
    finally:
        sys.modules.pop(name, None)
    assert len(seen) == 1
    assert seen[0] is mod
    assert mod.VALUE == 3


def test_after_import_runs_now_when_already_loaded(monkeypatch, clean_finders):
    name = "atomrl_hook_loaded_mod"
    mod = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, mod)
    seen: list[types.ModuleType] = []
    import_hooks.after_import(name, seen.append)
    assert seen == [mod]


# --------------------------------------------------------- fused worker naming


class _ActorWorker:
    def __init__(self, rank: int, world_size: int) -> None:
        self.rank = rank

    def train_step(self, x):
        return ("actor", self.rank, x)

    def _private(self):
        return "hidden"


class _RolloutWorker:
    def __init__(self, rank: int, world_size: int) -> None:
        self.rank = rank

    def generate(self, x):
        return ("rollout", self.rank, x)


def test_fused_worker_exports_prefixed_public_methods():
    cls = create_fused_worker_cls({"actor": _ActorWorker, "rollout": _RolloutWorker})
    assert "actor_train_step" in cls.__dict__
    assert "rollout_generate" in cls.__dict__
    assert "actor__private" not in cls.__dict__
    worker = cls(rank=2, world_size=4)
    assert worker.actor_train_step(7) == ("actor", 2, 7)
    assert worker.rollout_generate(8) == ("rollout", 2, 8)
    assert worker.health_check() == {"actor": True, "rollout": True}


def test_fused_worker_rejects_empty_map():
    with pytest.raises(ValueError):
        create_fused_worker_cls({})


# --------------------------------------------------------------- LumenConfig


def test_atom_op_tags_parse_and_drop_unknown(monkeypatch):
    monkeypatch.setenv("LUMEN_ATOM_OPS", "qkv")
    cfg = LumenConfig(atom_ops=" rmsnorm, gate_up ,bogus")
    assert cfg.atom_op_tags() == {"rmsnorm", "gate_up", "qkv"}


def test_atom_op_tags_empty_by_default(monkeypatch):
    monkeypatch.delenv("LUMEN_ATOM_OPS", raising=False)
    assert LumenConfig().atom_op_tags() == set()


# ------------------------------------------------------------- mismatch metrics


def test_mismatch_abs_max_and_count_reduce_correctly():
    delta = torch.tensor([[0.0, 0.5, -0.2], [0.0, 0.0, 0.1]])
    mask = torch.ones_like(delta)
    out = AtomActorWorker._mismatch_metrics(delta, mask, float(mask.sum()))
    assert out["mismatch_abs_max"] == pytest.approx(0.5)
    assert out["mismatch_count"] == 3.0
    RLTrainer._finalize_mismatch_metrics(out)
    assert out["mismatch/abs_max"] == pytest.approx(0.5)
    assert out["mismatch/count"] == 3.0
    assert "mismatch_abs_max" not in out
    assert "mismatch_count" not in out


def test_mismatch_padding_is_not_counted():
    delta = torch.tensor([[0.3, 0.0], [0.0, 0.0]])
    mask = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    masked = delta * mask
    out = AtomActorWorker._mismatch_metrics(masked, mask, float(mask.sum()))
    assert out["mismatch_count"] == 1.0
    assert out["mismatch_abs_max"] == pytest.approx(0.3)


# ------------------------------------------------------- FP8 blockscale weight


def _dequant(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    n, k = q.shape
    sx = scale.repeat_interleave(128, dim=0)[:n].repeat_interleave(128, dim=1)[:, :k]
    return q.float() * sx


def test_fp8_blockscale_shapes_and_roundtrip():
    torch.manual_seed(0)
    w = torch.randn(300, 200, dtype=torch.bfloat16)
    q, scale = quantize_weight_fp8_128x128(w, torch.float8_e4m3fn)
    assert q.shape == (300, 200)
    assert q.dtype == torch.float8_e4m3fn
    assert scale.shape == (3, 2)
    assert scale.dtype == torch.float32
    err = (_dequant(q, scale) - w.float()).norm() / w.float().norm()
    assert float(err) < 0.05


def test_fp8_blockscale_rejects_non_2d():
    with pytest.raises(ValueError):
        quantize_weight_fp8_128x128(torch.zeros(2, 3, 4), torch.float8_e4m3fn)


@pytest.mark.parametrize("shape", [(256, 256), (300, 200), (128, 384)])
def test_fp8_blockscale_matches_atom_bit_for_bit(shape):
    utils = pytest.importorskip("atom.quantization.quark.utils")
    torch.manual_seed(1)
    w = torch.randn(*shape, dtype=torch.bfloat16)
    q_ref, s_ref = utils.quantize_weight_to_fp8_128x128_blockscale(
        w, torch.float8_e4m3fn
    )
    q, s = quantize_weight_fp8_128x128(w, torch.float8_e4m3fn)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s, s_ref)


# ------------------------------------------------------ fixed-M GEMM chunks


def test_fixed_m_pads_and_chunks_every_call(monkeypatch):
    from atomrl.lumen.ops.gemm import stable_tgemm_mm as stm

    monkeypatch.setenv("ATOMRL_GEMM_FIXED_M", "8")
    calls: list[int] = []

    def raw_mm(gemm, x, weight, bias, otype):
        calls.append(x.shape[0])
        return x.float() @ weight.float().t()

    torch.manual_seed(0)
    x = torch.randn(5, 16)
    w = torch.randn(4, 16)
    out = stm.call_stable_tgemm_mm(raw_mm, None, x, w, None, torch.float32)
    assert calls == [8]  # every call runs at exactly the bucket size
    assert out.shape == (5, 4)
    assert torch.allclose(out, x @ w.t(), atol=1e-5)

    calls.clear()
    x20 = torch.randn(20, 16)
    out20 = stm.call_stable_tgemm_mm(raw_mm, None, x20, w, None, torch.float32)
    assert calls == [8, 8, 8]  # 20 rows -> chunks of 8, 8, 4 padded to 8
    assert torch.allclose(out20, x20 @ w.t(), atol=1e-5)


def test_fixed_m_disabled_keeps_per_m_shape(monkeypatch):
    from atomrl.lumen.ops.gemm import stable_tgemm_mm as stm

    monkeypatch.setenv("ATOMRL_GEMM_FIXED_M", "0")
    calls: list[int] = []

    def raw_mm(gemm, x, weight, bias, otype):
        calls.append(x.shape[0])
        return x.float() @ weight.float().t()

    monkeypatch.setitem(stm._stable_m_cache, (5, 4, 16), 5)
    x = torch.randn(5, 16)
    w = torch.randn(4, 16)
    stm.call_stable_tgemm_mm(raw_mm, None, x, w, None, torch.float32)
    assert calls == [5]


# ------------------------------------------------------ weight-sync session


@contextmanager
def _session_probe(log: list[str]):
    log.append("enter")
    try:
        yield
    finally:
        log.append("exit")


def test_weight_sync_session_falls_back_without_method():
    with _weight_sync_session(object()):
        pass


def test_weight_sync_session_uses_core_manager_session():
    log: list[str] = []

    class _CoreMgr:
        def weight_sync_session(self):
            return _session_probe(log)

    with _weight_sync_session(_CoreMgr()):
        log.append("body")
    assert log == ["enter", "body", "exit"]


# ------------------------------------------------- aligned rope_cache branch


def test_aligned_rope_cache_leaves_the_triton_branch(monkeypatch):
    """Prefill rope must run ATOM's aiter ``rotary_emb`` branch, not Triton.

    ATOM fixes ``use_triton_attn`` in ``__init__``, so flipping the env var for
    the call is not enough: the Triton ``fused_qk_rope_reshape_and_cache`` kernel
    rotates q and k with different arithmetic from the trainer's aiter RoPE.
    """
    pytest.importorskip("aiter")
    from atomrl.engine.alignment import decode_align

    seen: dict[str, object] = {}

    class _Impl:
        use_triton_attn = True

        def rope_cache(self, q, k, v, qkv, position, fwd_ctx):
            import os

            seen["triton"] = self.use_triton_attn
            seen["env"] = os.environ["ATOM_FORCE_ATTN_TRITON"]
            return q, k, v

        def dispatch_backend(self, fwd_ctx, q, k, v):
            return None

    monkeypatch.setenv("ATOM_FORCE_ATTN_TRITON", "1")
    monkeypatch.setenv("ATOMRL_ALIGN_DECODE", "1")
    monkeypatch.delenv("ATOMRL_ALIGN_CONTIG_KV", raising=False)
    monkeypatch.setattr(decode_align, "_flags", {})
    decode_align.patch_attention(types.SimpleNamespace(PagedAttentionImpl=_Impl))

    ctx = types.SimpleNamespace(context=types.SimpleNamespace(is_prefill=True))
    _Impl().rope_cache("q", "k", "v", None, None, ctx)

    assert seen == {"triton": False, "env": "0"}
    import os

    assert os.environ["ATOM_FORCE_ATTN_TRITON"] == "1"


def test_aligned_score_rows_matches_training_log_softmax(monkeypatch):
    """Rollout logprobs use the trainer's float32 ``log_softmax`` gather bit for bit."""
    pytest.importorskip("aiter")
    token_logprobs = pytest.importorskip("atom.model_engine.token_logprobs")
    from atomrl.engine.alignment import decode_align

    module = types.SimpleNamespace(_score_rows=token_logprobs._score_rows)
    decode_align._patch_score_rows(module)
    decode_align._patch_score_rows(module)
    assert module._score_rows._atomrl_log_softmax

    torch.manual_seed(0)
    logits = (torch.randn(6, 997) * 8).to(torch.bfloat16)
    logits[:, 990:] = float("-inf")
    rows = torch.tensor([0, 2, 3, 5])
    ids = torch.tensor([4, 0, 989, 17])

    monkeypatch.setenv("ATOMRL_ALIGN_DECODE", "1")
    monkeypatch.setattr(decode_align, "_flags", {})
    values, candidates, ranks = module._score_rows(logits, rows, ids, 3)
    expected = torch.log_softmax(logits[rows].float(), dim=-1)
    assert torch.equal(values[:, 0], expected.gather(-1, ids[:, None]).squeeze(-1))
    assert torch.equal(values[:, 1:], expected.gather(-1, candidates.long()))

    ref_values, ref_candidates, ref_ranks = token_logprobs._score_rows(
        logits, rows, ids, 3
    )
    assert torch.equal(candidates, ref_candidates)
    assert torch.equal(ranks, ref_ranks)
    assert torch.allclose(values, ref_values, atol=1e-5)

    monkeypatch.setenv("ATOMRL_ALIGN_DECODE", "0")
    monkeypatch.setattr(decode_align, "_flags", {})
    off = module._score_rows(logits, rows, ids, 3)
    assert torch.equal(off[0], ref_values)
