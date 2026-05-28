"""Phase 1 verification for the source-monitoring probe."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from core.trace import TraceWriter
from models import ModelScale, WaveAConfig, WaveAModel
from probes.source_monitoring import run_source_monitoring_probe
from sdk.validate_node import validate_node


def _tiny_model() -> WaveAModel:
    cfg = WaveAConfig.from_scale(ModelScale.TINY)
    cfg.max_patches = 16
    cfg.loop_blocks = 1
    cfg.prelude_layers = 1
    cfg.coda_layers = 1
    cfg.train_unrolls = 1
    return WaveAModel(cfg)


def test_probe_runs_end_to_end_with_three_injected_three_novel(tmp_path) -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    injected = ["the sky is blue", "water boils at 100C", "Paris is in France"]
    novel = ["the wall has eight pictures", "quartz refracts light", "Mars has two moons"]

    trace_path = tmp_path / "trace.jsonl"
    trace = TraceWriter(trace_path, run_id="source-monitoring-test")
    result = run_source_monitoring_probe(
        model,
        injected,
        novel,
        trace=trace,
        stage="probe.source_monitoring",
        checkpoint=0,
    )
    trace.close()

    assert result.n_injected == 3
    assert result.n_novel == 3
    # On a random-weight model the AUC is uninformative, but must be in [0, 1].
    assert 0.0 <= result.discrimination_auc <= 1.0

    lines = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
    types = [row.get("type") for row in lines]
    assert types.count("memory_write") == 3
    assert types.count("memory_read") == 6
    assert "developmental_curve_point" in types
    curve = next(row for row in lines if row.get("type") == "developmental_curve_point")
    assert curve["metric"] == "source_discrimination_signal_present"
    assert curve["expected_shape"] == "step_change"


def test_writes_restored_after_probe() -> None:
    model = _tiny_model()
    model.memory_writes_enabled = False
    trace = TraceWriter("/tmp/source-monitoring-restore-test.jsonl", run_id="restore-test")
    try:
        run_source_monitoring_probe(
            model,
            ["fact one"],
            ["fact two"],
            trace=trace,
            stage="probe.source_monitoring",
            checkpoint=0,
        )
    finally:
        trace.close()
    assert model.memory_writes_enabled is False


def test_source_monitoring_node_validates() -> None:
    node_path = Path(__file__).resolve().parents[1] / "nodes" / "memory" / "source_monitoring.v1.json"
    node = validate_node(node_path)
    assert node["category"] == "developmental"
    assert node["loop"] == "memory"
    assert set(node["introspection_required"]) >= {"read_memory", "write_memory"}
