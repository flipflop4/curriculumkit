from __future__ import annotations

import json

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from core.engine import CurriculumEngine
from core.training_state import StateVersionError, TrainingState


def test_training_state_round_trips_json(tmp_path) -> None:
    state = TrainingState(
        run_id="run-1",
        model_path="../vision.handwriting.mnist.pt",
        completed_stages=["vision.handwriting.mnist"],
        stage_metrics={
            "vision.handwriting.mnist": {
                "primary_metric": "accuracy",
                "primary_score": 0.93,
            }
        },
        capabilities_at_last_stage=["predict_confidence"],
        custom={"note": "kept inline"},
    )

    state.save(tmp_path)
    loaded = TrainingState.load(tmp_path)

    assert loaded == state


def test_training_state_rejects_schema_version_mismatch(tmp_path) -> None:
    state = TrainingState(run_id="run-1")
    state.save(tmp_path)
    path = tmp_path / "state.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = "2.0.0"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(StateVersionError, match="2.0.0"):
        TrainingState.load(tmp_path)


def test_training_state_custom_must_be_json_serializable(tmp_path) -> None:
    state = TrainingState(run_id="run-1", custom={"bad": object()})

    with pytest.raises(TypeError):
        state.save(tmp_path)


class FixedDataset(Dataset):
    def __init__(self, target: int = 0):
        self.target = target

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> dict:
        return {
            "observation": torch.ones(784),
            "target": torch.tensor(self.target, dtype=torch.long),
            "metadata": {"index": index},
        }


class FakeAdapter:
    def __init__(self, target: int = 0):
        self.target = target

    def get_dataloader(self, split: str, batch_size: int = 32, shuffle: bool = True):
        return DataLoader(FixedDataset(target=self.target), batch_size=batch_size)

    def cleanup(self) -> None:
        return None


class SimpleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(784, 10)
        with torch.no_grad():
            self.linear.weight.zero_()
            self.linear.bias.zero_()
            self.linear.bias[0] = 10.0

    def forward(self, x):
        return self.linear(x)


def test_engine_writes_state_file_when_state_is_implicit(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = _engine_with_adapter(monkeypatch)

    result = engine.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        max_epochs=1,
        trainer=_trainer(),
    )[0]

    state_path = (
        tmp_path
        / ".curriculum"
        / "checkpoints"
        / engine.last_run_id
        / "state"
        / "state.json"
    )
    loaded = TrainingState.load(state_path.parent)
    assert state_path.exists()
    assert loaded.run_id == engine.last_run_id
    assert loaded.completed_stages == ["vision.handwriting.mnist"]
    assert loaded.stage_metrics["vision.handwriting.mnist"]["primary_score"] == 1.0
    assert loaded.model_path == f"../{result.node_id}.pt"


def test_engine_resume_uses_training_state_completed_stages(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = _engine_with_adapter(monkeypatch)

    engine.run(
        ["vision.handwriting.mnist", "vision.handwriting.fashion"],
        model=SimpleModel(),
        max_epochs=1,
        trainer=_trainer(),
    )
    run_id = engine.last_run_id

    resumed = _engine_with_adapter(monkeypatch)
    results = resumed.run(
        ["vision.handwriting.mnist", "vision.handwriting.fashion"],
        model=SimpleModel(),
        max_epochs=1,
        trainer=_trainer(),
        resume_from=run_id,
    )

    assert results == []


def test_stage_callback_returning_state_is_honoured(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = _engine_with_adapter(monkeypatch)

    def callback(model, stage, metrics):
        returned_state = TrainingState(
            run_id=engine.last_run_id,
            custom={"source": "callback"},
        )
        returned_state.custom["stage"] = stage
        return {"model": model, "state": returned_state}

    engine.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        max_epochs=1,
        trainer=_trainer(),
        checkpoint_dir=tmp_path / "ckpts",
        on_stage_complete=callback,
    )

    loaded = TrainingState.load(tmp_path / "ckpts" / engine.last_run_id / "state")
    assert loaded.custom == {"source": "callback", "stage": "vision.handwriting.mnist"}
    assert loaded.completed_stages == ["vision.handwriting.mnist"]


def _engine_with_adapter(monkeypatch) -> CurriculumEngine:
    engine = CurriculumEngine()
    monkeypatch.setattr(
        engine,
        "_get_adapter",
        lambda node_spec, **kwargs: FakeAdapter(target=0),
    )
    return engine


def _trainer():
    def trainer(model, dataloader, epoch: int) -> float:
        return 0.1

    return trainer
