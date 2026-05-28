"""Smoke test for the Wave A base model at "tiny" and "micro" scales.

Verifies the model instantiates, forward-passes, and satisfies all six
introspection protocols with non-trivial (non-zero, finite, correct shape)
outputs. Runs on CPU in well under 60 seconds.
"""

from __future__ import annotations

import pytest
import torch

from core.introspection import (
    INTROSPECTION_PROTOCOLS,
    SupportsConfidence,
    SupportsExpertTrace,
    SupportsMemoryRead,
    SupportsMemoryWrite,
    SupportsRoutingTrace,
    SupportsSurprise,
    capabilities,
)
from models import ModelScale, WaveAConfig, WaveAModel


def _tiny_model() -> WaveAModel:
    cfg = WaveAConfig.from_scale(ModelScale.TINY)
    cfg.max_patches = 32
    cfg.loop_blocks = 2
    cfg.prelude_layers = 1
    cfg.coda_layers = 1
    cfg.train_unrolls = 2
    return WaveAModel(cfg)


def test_tiny_model_instantiates() -> None:
    model = _tiny_model()
    params = sum(p.numel() for p in model.parameters())
    # Smoke-scaled tiny config keeps the test cheap; full tiny is ~50M.
    assert params > 100_000, f"too few params: {params}"


def test_forward_pass_returns_logits() -> None:
    model = _tiny_model()
    byte_ids = torch.randint(0, model.cfg.vocab_size, (2, 32), dtype=torch.long)
    with torch.no_grad():
        logits = model(byte_ids)
    assert logits.shape == (2, 32, model.cfg.vocab_size)
    assert torch.isfinite(logits).all()


def test_supports_all_six_protocols() -> None:
    model = _tiny_model()
    assert isinstance(model, SupportsConfidence)
    assert isinstance(model, SupportsSurprise)
    assert isinstance(model, SupportsMemoryRead)
    assert isinstance(model, SupportsMemoryWrite)
    assert isinstance(model, SupportsRoutingTrace)
    assert isinstance(model, SupportsExpertTrace)
    caps = capabilities(model)
    assert caps == set(INTROSPECTION_PROTOCOLS)


def test_predict_confidence_returns_per_batch_floats() -> None:
    model = _tiny_model()
    byte_ids = torch.randint(0, model.cfg.vocab_size, (3, 32), dtype=torch.long)
    confidence = model.predict_confidence(byte_ids)
    assert confidence.shape == (3,)
    assert (confidence >= 0).all() and (confidence <= 1).all()
    assert torch.isfinite(confidence).all()


def test_estimate_surprise_returns_per_batch_non_negative() -> None:
    model = _tiny_model()
    byte_ids = torch.randint(0, model.cfg.vocab_size, (2, 32), dtype=torch.long)
    surprise = model.estimate_surprise(byte_ids)
    assert surprise.shape == (2,)
    assert (surprise >= 0).all()
    # Random input through a random model should be far from zero.
    assert surprise.sum().item() > 0


def test_route_trace_reflects_latest_forward() -> None:
    model = _tiny_model()
    a = torch.randint(0, model.cfg.vocab_size, (1, 32), dtype=torch.long)
    b = torch.randint(0, model.cfg.vocab_size, (1, 32), dtype=torch.long)
    with torch.no_grad():
        model(a)
    trace_a = model.route_trace()
    with torch.no_grad():
        model(b)
    trace_b = model.route_trace()
    expected_keys = {
        "experts_active",
        "weights",
        "entropy",
        "unroll_count",
        "halting_prob_mean",
    }
    for trace in (trace_a, trace_b):
        assert set(trace.keys()) == expected_keys
        assert len(trace["experts_active"]) > 0
        assert len(trace["weights"]) == len(trace["experts_active"])
        assert trace["entropy"] >= 0
        assert trace["unroll_count"] >= 1
        assert 0.0 <= trace["halting_prob_mean"] <= 1.0


def test_abstain_head_modulates_confidence() -> None:
    """confidence = halt * (1 - abstain). High abstain reduces confidence."""

    model = _tiny_model()
    byte_ids = torch.randint(0, model.cfg.vocab_size, (2, 32), dtype=torch.long)
    with torch.no_grad():
        model(byte_ids)
    halt = model.loop.last_halting_prob.mean(dim=-1)
    abstain = model.loop.last_abstain_prob.mean(dim=-1)
    expected = (halt * (1.0 - abstain)).clamp(0.0, 1.0)
    assert torch.allclose(model.loop.confidence(), expected)


def test_expert_trace_returns_full_ecology() -> None:
    model = _tiny_model()
    byte_ids = torch.randint(0, model.cfg.vocab_size, (2, 32), dtype=torch.long)
    with torch.no_grad():
        model(byte_ids)
    trace = model.expert_trace()
    assert set(trace.keys()) == {"expert_ids", "utilization", "spawned_this_step"}
    assert len(trace["expert_ids"]) == model.cfg.num_experts
    assert all(isinstance(v, float) for v in trace["utilization"].values())


def test_read_memory_returns_records() -> None:
    model = _tiny_model()
    records = model.read_memory("test query", k=3)
    assert isinstance(records, list)
    assert len(records) <= 3
    for record in records:
        assert "content" in record
        assert "provenance" in record
        assert "timestamp" in record


def test_write_memory_no_op_when_writes_disabled() -> None:
    model = _tiny_model()
    model.cfg.memory_writes_enabled = False
    before = [p.clone() for p in model.memory.persistent.parameters()]
    model.write_memory("a fact", provenance="probe.test")
    after = list(model.memory.persistent.parameters())
    for b, a in zip(before, after):
        assert torch.allclose(b, a)


def test_write_memory_perturbs_persistent_when_enabled() -> None:
    model = _tiny_model()
    model.cfg.memory_writes_enabled = True
    before = [p.clone() for p in model.memory.persistent.parameters()]
    model.write_memory("a fact", provenance="probe.test")
    after = list(model.memory.persistent.parameters())
    any_changed = any(not torch.allclose(b, a) for b, a in zip(before, after))
    assert any_changed


def test_unroll_count_recorded() -> None:
    model = _tiny_model()
    byte_ids = torch.randint(0, model.cfg.vocab_size, (1, 32), dtype=torch.long)
    with torch.no_grad():
        model(byte_ids, unrolls=3)
    assert model.loop.last_unroll_count == 3


# ---------------------------------------------------------------------------
# MICRO scale smoke tests (CPU)
# ---------------------------------------------------------------------------


def _micro_model() -> WaveAModel:
    cfg = WaveAConfig.from_scale(ModelScale.MICRO)
    cfg.max_patches = 32
    cfg.loop_blocks = 2
    cfg.prelude_layers = 1
    cfg.coda_layers = 1
    cfg.train_unrolls = 2
    return WaveAModel(cfg)


def test_micro_model_instantiates() -> None:
    model = _micro_model()
    params = sum(p.numel() for p in model.parameters())
    assert params > 100_000, f"too few params: {params}"


def test_micro_forward_pass_returns_logits() -> None:
    model = _micro_model()
    byte_ids = torch.randint(0, model.cfg.vocab_size, (2, 32), dtype=torch.long)
    with torch.no_grad():
        logits = model(byte_ids)
    assert logits.shape == (2, 32, model.cfg.vocab_size)
    assert torch.isfinite(logits).all()


def test_micro_supports_all_six_protocols() -> None:
    model = _micro_model()
    assert isinstance(model, SupportsConfidence)
    assert isinstance(model, SupportsSurprise)
    assert isinstance(model, SupportsMemoryRead)
    assert isinstance(model, SupportsMemoryWrite)
    assert isinstance(model, SupportsRoutingTrace)
    assert isinstance(model, SupportsExpertTrace)
    caps = capabilities(model)
    assert caps == set(INTROSPECTION_PROTOCOLS)


def test_micro_predict_confidence_shape() -> None:
    model = _micro_model()
    byte_ids = torch.randint(0, model.cfg.vocab_size, (3, 32), dtype=torch.long)
    confidence = model.predict_confidence(byte_ids)
    assert confidence.shape == (3,)
    assert (confidence >= 0).all() and (confidence <= 1).all()


def test_micro_estimate_surprise_non_negative() -> None:
    model = _micro_model()
    byte_ids = torch.randint(0, model.cfg.vocab_size, (2, 32), dtype=torch.long)
    surprise = model.estimate_surprise(byte_ids)
    assert surprise.shape == (2,)
    assert (surprise >= 0).all()
    assert surprise.sum().item() > 0


# ---------------------------------------------------------------------------
# MICRO scale GPU forward-pass (bf16) — skipped when CUDA unavailable
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_micro_forward_pass_gpu_bf16() -> None:
    """Verify MICRO fits in VRAM at bf16 without OOM (no gradient checkpointing needed for fwd)."""
    cfg = WaveAConfig.from_scale(ModelScale.MICRO)
    model = WaveAModel(cfg).to(torch.bfloat16).cuda()
    # (1 sequence, 16 patches × 4 bytes) = flat shape (1, 64)
    byte_ids = torch.randint(0, cfg.vocab_size, (1, 64), dtype=torch.long).cuda()
    with torch.no_grad():
        logits = model(byte_ids)
    assert logits.shape == (1, 64, cfg.vocab_size)
    assert torch.isfinite(logits.float()).all()
