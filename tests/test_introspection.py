from __future__ import annotations

import json

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from core.engine import CurriculumEngine
from core.introspection import MissingCapabilityError, capabilities


class FixedDataset(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> dict:
        return {
            "observation": torch.ones(784),
            "target": torch.tensor(0, dtype=torch.long),
            "metadata": {"index": index},
        }


class FakeAdapter:
    def get_dataloader(self, split: str, batch_size: int = 32, shuffle: bool = True):
        return DataLoader(FixedDataset(), batch_size=batch_size)

    def cleanup(self) -> None:
        return None


class BaseModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(784, 10)
        with torch.no_grad():
            self.linear.weight.zero_()
            self.linear.bias.zero_()
            self.linear.bias[0] = 10.0

    def forward(self, x):
        return self.linear(x)


class ConfidenceAndSurpriseModel(BaseModel):
    def predict_confidence(self, batch):
        return torch.ones(len(batch["target"]))

    def estimate_surprise(self, observation, context=None):
        return torch.zeros(len(observation))


class FullyIntrospectiveModel(ConfidenceAndSurpriseModel):
    def read_memory(self, query, k: int = 1) -> list[dict]:
        return [{"content": query, "provenance": "test", "timestamp": 0}][:k]

    def write_memory(self, content, provenance: str) -> None:
        self._last_memory_write = {"content": content, "provenance": provenance}

    def route_trace(self) -> dict:
        return {"experts_active": [0], "weights": [1.0], "entropy": 0.0}

    def expert_trace(self) -> dict:
        return {"expert_ids": [0], "utilization": {0: 1.0}, "spawned_this_step": []}


def test_capabilities_reports_structural_protocol_matches() -> None:
    model = ConfidenceAndSurpriseModel()

    assert capabilities(model) == {"estimate_surprise", "predict_confidence"}


def test_protocols_import_from_public_shim() -> None:
    from curriculumkit.introspection import SupportsConfidence

    assert isinstance(ConfidenceAndSurpriseModel(), SupportsConfidence)


def test_engine_raises_missing_capability(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = _engine_with_node(monkeypatch, introspection_required=["predict_confidence"])

    with pytest.raises(MissingCapabilityError, match="vision.handwriting.mnist"):
        engine.run(
            ["vision.handwriting.mnist"],
            model=BaseModel(),
            max_epochs=1,
            trainer=_trainer(),
        )


def test_engine_runs_when_capability_is_present(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = _engine_with_node(
        monkeypatch,
        introspection_required=[
            "predict_confidence",
            "estimate_surprise",
            "read_memory",
            "write_memory",
            "route_trace",
            "expert_trace",
        ],
    )

    results = engine.run(
        ["vision.handwriting.mnist"],
        model=FullyIntrospectiveModel(),
        max_epochs=1,
        trainer=_trainer(),
    )

    assert results[0].node_id == "vision.handwriting.mnist"


def test_engine_traces_present_and_missing_capabilities(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    trace_dir = tmp_path / "traces"
    engine = _engine_with_node(
        monkeypatch,
        introspection_required=["predict_confidence", "write_memory"],
    )

    with pytest.raises(MissingCapabilityError):
        engine.run(
            ["vision.handwriting.mnist"],
            model=ConfidenceAndSurpriseModel(),
            max_epochs=1,
            trainer=_trainer(),
            trace_dir=trace_dir,
        )

    trace_path = next(trace_dir.glob("*/trace.jsonl"))
    rows = [
        json.loads(row)
        for row in trace_path.read_text(encoding="utf-8").splitlines()
    ]
    event = next(row for row in rows if row["event"] == "introspection_capabilities")
    assert event["present"] == ["estimate_surprise", "predict_confidence"]
    assert event["missing"] == ["write_memory"]


def _engine_with_node(monkeypatch, introspection_required: list[str]) -> CurriculumEngine:
    import core.engine as engine_module

    engine = CurriculumEngine()
    monkeypatch.setattr(engine, "_get_adapter", lambda node_spec, **kwargs: FakeAdapter())

    original_load_node = engine_module.load_node

    def load_node_with_introspection(stage_ref):
        node = original_load_node(stage_ref)
        node["introspection_required"] = introspection_required
        return node

    monkeypatch.setattr(engine_module, "load_node", load_node_with_introspection)
    return engine


def _trainer():
    def trainer(model, dataloader, epoch: int) -> float:
        return 0.1

    return trainer
