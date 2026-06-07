from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

import core.engine as engine_module
from core.engine import CurriculumEngine
from core.trace import DEVELOPMENTAL_TRACE_EVENT_FIELDS, TraceWriter
from core.trace_analysis import developmental_curve
from core.trace_events import (
    emit_capability_check,
    emit_checkpoint_metric,
    emit_developmental_curve_point,
    emit_expert_event,
    emit_memory_read,
    emit_memory_write,
    emit_routing_summary,
    emit_self_correction,
    emit_surprise,
)


class FixedDataset(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> dict:
        return {
            "observation": torch.ones(4),
            "target": torch.tensor(0, dtype=torch.long),
            "metadata": {"index": index},
        }


class FakeAdapter:
    def __init__(self, node_spec: dict):
        self.node_spec = node_spec

    def get_dataloader(self, split: str, batch_size: int = 32, shuffle: bool = True):
        return DataLoader(FixedDataset(), batch_size=batch_size)


class SimpleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 2)
        with torch.no_grad():
            self.linear.weight.zero_()
            self.linear.bias.zero_()
            self.linear.bias[0] = 10.0

    def forward(self, x):
        return self.linear(x)


class TraceableModel(SimpleModel):
    def route_trace(self) -> dict:
        return {"experts_active": [1], "weights": [1.0], "entropy": 0.0}

    def expert_trace(self) -> dict:
        return {"events": [{"kind": "spawn", "expert_ids": [2]}]}


def _rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_trace_event_helpers_emit_documented_fields(tmp_path) -> None:
    path = tmp_path / "trace.jsonl"
    trace = TraceWriter(path, run_id="run-1")

    emit_checkpoint_metric(trace, stage="s", step=1, metric="acc", value=0.5)
    emit_surprise(trace, stage="s", step=1, sample_id="a", surprise_value=1.5)
    emit_memory_write(trace, stage="s", step=1, provenance="probe", content_hash="abc")
    emit_memory_read(trace, stage="s", step=1, query_hash="def", k=3, hit_count=2)
    emit_routing_summary(
        trace,
        stage="s",
        step=1,
        experts_active=[1],
        weights=[1.0],
        entropy=0.0,
    )
    emit_expert_event(trace, stage="s", step=1, kind="spawn", expert_ids=[2])
    emit_capability_check(
        trace,
        stage="s",
        required=["route_trace"],
        present=["route_trace"],
        missing=[],
    )
    emit_self_correction(
        trace,
        stage="s",
        step=1,
        sample_id="a",
        from_prediction=0,
        to_prediction=1,
        reason="contradiction_marker",
    )
    emit_developmental_curve_point(
        trace,
        stage="s",
        checkpoint=1,
        metric="acc",
        value=0.5,
        expected_shape="monotonic_rise",
    )
    trace.close()

    rows = _rows(path)
    assert [row["type"] for row in rows] == list(DEVELOPMENTAL_TRACE_EVENT_FIELDS)
    for row in rows:
        assert set(row) == set(DEVELOPMENTAL_TRACE_EVENT_FIELDS[row["type"]])
        assert row["run_id"] == "run-1"
        assert row["ts"]


def test_expert_event_rejects_unknown_kind(tmp_path) -> None:
    trace = TraceWriter(tmp_path / "trace.jsonl", run_id="run-1")
    with pytest.raises(ValueError, match="expert_event kind"):
        emit_expert_event(trace, stage="s", step=1, kind="split", expert_ids=[1])
    trace.close()


def test_developmental_curve_returns_sorted_deduped_points(tmp_path) -> None:
    path = tmp_path / "trace.jsonl"
    trace = TraceWriter(path, run_id="run-1")
    emit_developmental_curve_point(
        trace,
        stage="target",
        checkpoint=2,
        metric="acc",
        value=0.2,
        expected_shape="monotonic_rise",
    )
    emit_developmental_curve_point(
        trace,
        stage="target",
        checkpoint=1,
        metric="acc",
        value=0.1,
        expected_shape="monotonic_rise",
    )
    emit_developmental_curve_point(
        trace,
        stage="target",
        checkpoint=2,
        metric="acc",
        value=0.25,
        expected_shape="monotonic_rise",
    )
    emit_developmental_curve_point(
        trace,
        stage="other",
        checkpoint=1,
        metric="acc",
        value=0.9,
        expected_shape="monotonic_rise",
    )
    trace.close()

    assert developmental_curve(path, "target", "acc") == [(1, 0.1), (2, 0.25)]


def test_capability_check_events_fire_once_per_stage_start(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = CurriculumEngine()
    monkeypatch.setattr(
        engine,
        "_get_adapter",
        lambda node_spec, **kwargs: FakeAdapter(node_spec),
    )
    trace_dir = tmp_path / "traces"

    engine.run(
        ["vision.handwriting.mnist", "vision.handwriting.fashion"],
        model=SimpleModel(),
        max_epochs=1,
        trainer=lambda model, dataloader, epoch: 0.1,
        trace_dir=trace_dir,
        save_checkpoints=False,
    )

    trace_path = next(trace_dir.glob("*/trace.jsonl"))
    capability_rows = [
        row for row in _rows(trace_path) if row.get("type") == "capability_check"
    ]
    assert [row["stage"] for row in capability_rows] == [
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
    ]


def test_engine_emits_metric_curve_routing_and_expert_events(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = CurriculumEngine()
    monkeypatch.setattr(
        engine,
        "_get_adapter",
        lambda node_spec, **kwargs: FakeAdapter(node_spec),
    )

    original_load_node = engine_module.load_node

    def load_node_with_curve(stage_id: str) -> dict:
        node = original_load_node(stage_id)
        node["input_schema"] = {"shape": [4], "dtype": "float32", "range": [0, 1]}
        node["expected_curve"] = {
            "metric": "accuracy",
            "shape": "monotonic_rise",
            "checkpoints": [1],
        }
        return node

    monkeypatch.setattr(engine_module, "load_node", load_node_with_curve)
    trace_dir = tmp_path / "traces"

    engine.run(
        ["vision.handwriting.mnist"],
        model=TraceableModel(),
        max_epochs=1,
        trainer=lambda model, dataloader, epoch: 0.1,
        trace_dir=trace_dir,
        save_checkpoints=False,
    )

    trace_path = next(trace_dir.glob("*/trace.jsonl"))
    types = [row.get("type") for row in _rows(trace_path)]
    assert "checkpoint_metric" in types
    assert "developmental_curve_point" in types
    assert "routing_summary" in types
    assert "expert_event" in types
