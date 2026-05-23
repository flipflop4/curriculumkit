from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from core.checkpoint import load_checkpoint
from core.engine import CurriculumEngine
from core.exceptions import CurriculumStageError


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


def test_model_instance_behaviour_is_unchanged(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = _engine_with_adapter(monkeypatch)
    model = SimpleModel()

    results = engine.run(
        ["vision.handwriting.mnist", "vision.handwriting.fashion"],
        model=model,
        max_epochs=1,
        trainer=_trainer(),
    )

    first_state, _ = load_checkpoint(results[0].checkpoint_path)
    second_state, _ = load_checkpoint(results[1].checkpoint_path)
    assert second_state["linear.bias"][0] > first_state["linear.bias"][0]


def test_model_factory_is_called_once_and_reused(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = _engine_with_adapter(monkeypatch)
    calls = []
    instances = []

    def factory():
        calls.append("called")
        model = SimpleModel()
        instances.append(model)
        return model

    results = engine.run(
        ["vision.handwriting.mnist", "vision.handwriting.fashion"],
        model=factory,
        max_epochs=1,
        trainer=_trainer(),
    )

    assert calls == ["called"]
    assert len(instances) == 1
    first_state, _ = load_checkpoint(results[0].checkpoint_path)
    second_state, _ = load_checkpoint(results[1].checkpoint_path)
    assert second_state["linear.bias"][0] > first_state["linear.bias"][0]


def test_model_factory_can_be_used_for_resume(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    checkpoint_dir = tmp_path / "ckpts"
    engine = _engine_with_adapter(monkeypatch)

    engine.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        max_epochs=1,
        trainer=_trainer(),
        checkpoint_dir=checkpoint_dir,
    )
    run_id = engine.last_run_id

    resumed = _engine_with_adapter(monkeypatch)
    results = resumed.run(
        ["vision.handwriting.mnist", "vision.handwriting.fashion"],
        model=SimpleModel,
        max_epochs=1,
        trainer=_trainer(),
        checkpoint_dir=checkpoint_dir,
        resume_from=run_id,
    )

    assert [result.node_id for result in results] == ["vision.handwriting.fashion"]


def test_model_factory_error_has_stage_context(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = _engine_with_adapter(monkeypatch)

    def factory():
        raise RuntimeError("factory boom")

    with pytest.raises(CurriculumStageError) as exc_info:
        engine.run(
            ["vision.handwriting.mnist"],
            model=factory,
            max_epochs=1,
            trainer=_trainer(),
        )

    assert exc_info.value.stage_id == "vision.handwriting.mnist"
    assert "factory boom" in str(exc_info.value)


def _engine_with_adapter(monkeypatch) -> CurriculumEngine:
    engine = CurriculumEngine()
    monkeypatch.setattr(engine, "_get_adapter", lambda node_spec, **kwargs: FakeAdapter())
    return engine


def _trainer():
    def trainer(model, dataloader, epoch: int) -> float:
        with torch.no_grad():
            model.linear.bias[0] += 0.01
        return 0.1

    return trainer
