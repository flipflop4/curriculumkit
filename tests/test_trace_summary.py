"""Tests for the Wave A trace summarizer (Task 44)."""

from __future__ import annotations

import json

import pytest

from core.trace_summary import (
    make_synthetic_trace,
    render_summary,
    summarize_trace,
)


def test_synthetic_trace_writes_events(tmp_path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    make_synthetic_trace(trace_path, num_checkpoints=3, num_experts=8)
    lines = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
    types = {row.get("type") for row in lines}
    assert "checkpoint_metric" in types
    assert "routing_summary" in types
    assert "expert_event" in types


def test_summarize_trace_extracts_curves(tmp_path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    make_synthetic_trace(trace_path, num_checkpoints=4)
    summary = summarize_trace(trace_path)
    assert len(summary.checkpoints) == 4
    assert len(summary.recurrence_depth) == 4
    assert len(summary.mag_gate_weights_over_time) == 4
    assert set(summary.expert_activation_per_domain.keys()) == {"lang_bytes", "vision_world"}
    # The mag gate distribution rows should sum to roughly 1.0 each.
    for row in summary.mag_gate_weights_over_time:
        s = row["core"] + row["contextual"] + row["persistent"]
        assert 0.9 < s < 1.1, f"gate weights did not sum near 1: {s}"
    # The spawn expert_event from the synthetic trace should be captured.
    assert any(event["kind"] == "spawn" for event in summary.expert_events)


def test_render_summary_writes_json_and_figures(tmp_path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    out_dir = tmp_path / "summary_out"
    make_synthetic_trace(trace_path, num_checkpoints=3)
    summary = render_summary(trace_path, out_dir)
    assert (out_dir / "summary.json").exists()
    data = json.loads((out_dir / "summary.json").read_text())
    assert "recurrence_depth" in data
    assert "mag_gate_weights_over_time" in data
    # If matplotlib is available, all three figures land.
    try:
        import matplotlib  # noqa: F401
        has_mpl = True
    except ImportError:
        has_mpl = False
    if has_mpl:
        assert (out_dir / "recurrence_depth.png").exists()
        assert (out_dir / "expert_heatmap.png").exists()
        assert (out_dir / "mag_gate_distribution.png").exists()
    else:
        assert "matplotlib not available" in " ".join(summary["notes"])


def test_summarizer_handles_empty_trace(tmp_path) -> None:
    trace_path = tmp_path / "empty.jsonl"
    trace_path.write_text("")
    summary = summarize_trace(trace_path)
    assert summary.checkpoints == []
    assert summary.recurrence_depth == {}


def test_summarizer_raises_on_missing_file(tmp_path) -> None:
    missing = tmp_path / "nope.jsonl"
    with pytest.raises(FileNotFoundError):
        summarize_trace(missing)


def test_real_probe_trace_populates_recurrence_depth(tmp_path) -> None:
    """End-to-end: the calibration probe emits the recurrence_depth metric that
    the Task 44 summarizer reads. This catches the Issue 3 regression where
    probes did not emit recurrence_depth and the curve was empty on real traces.
    """

    import torch

    from core.trace import TraceWriter
    from models import ModelScale, WaveAConfig, WaveAModel
    from probes.calibration import run_calibration_probe

    cfg = WaveAConfig.from_scale(ModelScale.TINY)
    cfg.max_patches = 16
    cfg.loop_blocks = 1
    cfg.prelude_layers = 1
    cfg.coda_layers = 1
    cfg.train_unrolls = 3
    model = WaveAModel(cfg)

    trace_path = tmp_path / "probe-trace.jsonl"
    trace = TraceWriter(trace_path, run_id="probe-summary-integration")
    byte_ids = torch.randint(0, model.cfg.vocab_size, (4, 16), dtype=torch.long)
    correct = torch.randint(0, 2, (4,))
    run_calibration_probe(
        model,
        [(byte_ids, correct)],
        trace=trace,
        stage="probe.calibration",
        checkpoint=0,
    )
    trace.close()

    summary = summarize_trace(trace_path)
    assert summary.recurrence_depth, "probe must emit recurrence_depth so Task 44 has a source"
    assert summary.recurrence_depth[0] == 3.0
    # The probe also emits a routing_summary event, so the expert heatmap has data.
    assert summary.expert_activation_per_domain
