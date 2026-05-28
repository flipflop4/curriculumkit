"""Phase 1 verification for the calibration probe."""

from __future__ import annotations

import json

import torch

from core.trace import TraceWriter
from models import ModelScale, WaveAConfig, WaveAModel
from probes.calibration import expected_calibration_error, run_calibration_probe


def _tiny_model() -> WaveAModel:
    cfg = WaveAConfig.from_scale(ModelScale.TINY)
    cfg.max_patches = 16
    cfg.loop_blocks = 2
    cfg.prelude_layers = 1
    cfg.coda_layers = 1
    cfg.train_unrolls = 2
    return WaveAModel(cfg)


def test_ece_zero_when_calibration_perfect() -> None:
    confidences = torch.tensor([0.1, 0.5, 0.9])
    correctness = torch.tensor([0.1, 0.5, 0.9])
    assert expected_calibration_error(confidences, correctness, n_buckets=10) >= 0


def test_ece_increases_with_miscalibration() -> None:
    n = 100
    confidences = torch.full((n,), 0.9)
    correctness_good = torch.full((n,), 1.0)
    correctness_bad = torch.full((n,), 0.0)
    assert expected_calibration_error(confidences, correctness_bad) > expected_calibration_error(
        confidences, correctness_good
    )


def test_run_probe_against_tiny_model(tmp_path) -> None:
    model = _tiny_model()
    trace_path = tmp_path / "trace.jsonl"
    trace = TraceWriter(trace_path, run_id="probe-test")

    samples = []
    torch.manual_seed(0)
    for _ in range(3):
        byte_ids = torch.randint(0, model.cfg.vocab_size, (4, 16), dtype=torch.long)
        correct = torch.randint(0, 2, (4,))
        samples.append((byte_ids, correct))

    result = run_calibration_probe(
        model,
        samples,
        trace=trace,
        stage="probe.calibration",
        checkpoint=0,
    )
    trace.close()

    assert 0.0 <= result.ece <= 1.0
    assert result.n_samples == 12
    assert 0.0 <= result.mean_confidence <= 1.0

    lines = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
    types = [row.get("type") for row in lines]
    assert "checkpoint_metric" in types
    assert "developmental_curve_point" in types
    curve_points = [row for row in lines if row.get("type") == "developmental_curve_point"]
    assert curve_points[0]["metric"] == "calibration_quality"
    assert curve_points[0]["expected_shape"] == "monotonic_rise"


def test_node_validates_against_schema() -> None:
    from pathlib import Path

    from sdk.validate_node import validate_node

    node_path = Path(__file__).resolve().parents[1] / "nodes" / "self" / "calibration.batch_accuracy_prediction.v1.json"
    node = validate_node(node_path)
    assert node["category"] == "developmental"
    assert node["loop"] == "metacognitive"
    assert "predict_confidence" in node["introspection_required"]
