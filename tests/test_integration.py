from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

import curriculumkit as curriculum
from core.checkpoint import load_checkpoint
from core.exceptions import CurriculumConfigError, CurriculumStageError


class IntegrationDataset(Dataset):
    def __init__(self, target: int = 0, size: int = 8):
        self.target = target
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> dict:
        return {
            "observation": torch.ones(784),
            "target": torch.tensor(self.target, dtype=torch.long),
            "metadata": {"index": index},
        }


class IntegrationAdapter:
    def __init__(self, node_spec: dict, target: int = 0):
        self.node_spec = node_spec
        self.target = target

    def get_dataset(self, split: str):
        return IntegrationDataset(target=self.target)

    def get_dataloader(self, split: str, batch_size: int = 32, shuffle: bool = True):
        return DataLoader(self.get_dataset(split), batch_size=batch_size)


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


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))


def patch_engine_adapter(monkeypatch, target: int = 0):
    monkeypatch.setattr(
        "core.engine.CurriculumEngine._get_adapter",
        lambda self, node_spec, **kwargs: IntegrationAdapter(node_spec, target=target),
    )


def trainer(loss: float = 0.1):
    def _trainer(model, dataloader, epoch: int) -> float:
        with torch.no_grad():
            model.linear.bias[0] += 0.01
        return loss

    return _trainer


def test_basic_two_stage_progression(monkeypatch) -> None:
    patch_engine_adapter(monkeypatch, target=0)

    results = curriculum.run(
        ["vision.handwriting.mnist", "vision.handwriting.fashion"],
        model=SimpleModel(),
        max_epochs=5,
        trainer=trainer(),
    )

    assert len(results) == 2
    assert results[0].node_id == "vision.handwriting.mnist"
    assert results[1].node_id == "vision.handwriting.fashion"
    assert isinstance(results[0].evaluation.primary_score, float)


def test_threshold_based_advancement_before_max_epochs(monkeypatch) -> None:
    patch_engine_adapter(monkeypatch, target=0)

    results = curriculum.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        progression_threshold=0.9,
        max_epochs=5,
        trainer=trainer(),
    )

    assert results[0].epochs_run == 1
    assert results[0].threshold_met is True


def test_max_epochs_escape_when_threshold_not_met(monkeypatch) -> None:
    patch_engine_adapter(monkeypatch, target=1)

    results = curriculum.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        progression_threshold=0.9,
        max_epochs=3,
        trainer=trainer(),
    )

    assert results[0].epochs_run == 3
    assert results[0].threshold_met is False


def test_callback_called_and_model_modified(monkeypatch) -> None:
    patch_engine_adapter(monkeypatch, target=0)
    modified = []

    def my_callback(model, stage, metrics):
        modified.append(stage)
        model.callback_seen = True
        return model

    model = SimpleModel()
    curriculum.run(
        ["vision.handwriting.mnist", "vision.handwriting.fashion"],
        model=model,
        max_epochs=2,
        trainer=trainer(),
        on_stage_complete=my_callback,
    )

    assert modified == ["vision.handwriting.mnist", "vision.handwriting.fashion"]
    assert model.callback_seen is True


def test_callback_returns_state_dict(monkeypatch) -> None:
    patch_engine_adapter(monkeypatch, target=0)

    def state_callback(model, stage, metrics):
        return {"model": model, "custom_data": "anything"}

    results = curriculum.run(
        ["vision.handwriting.mnist", "vision.handwriting.fashion"],
        model=SimpleModel(),
        max_epochs=2,
        trainer=trainer(),
        on_stage_complete=state_callback,
    )

    assert len(results) == 2


def test_mix_stage_in_sequence(monkeypatch) -> None:
    patch_engine_adapter(monkeypatch, target=0)

    results = curriculum.run(
        [
            "vision.handwriting.mnist",
            "vision.handwriting.fashion",
            curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion"),
        ],
        model=SimpleModel(),
        max_epochs=2,
        trainer=trainer(),
    )

    assert len(results) == 3
    assert results[2].node_id.startswith("mix.")


def test_weight_carry_forward_between_stages(monkeypatch) -> None:
    patch_engine_adapter(monkeypatch, target=1)
    model = SimpleModel()

    results = curriculum.run(
        ["vision.handwriting.mnist", "vision.handwriting.fashion"],
        model=model,
        progression_threshold=1.1,
        max_epochs=1,
        trainer=trainer(),
    )

    first_state, _ = load_checkpoint(results[0].checkpoint_path)
    second_state, _ = load_checkpoint(results[1].checkpoint_path)
    assert second_state["linear.bias"][0] > first_state["linear.bias"][0]


def test_version_pinned_stage_id_resolves(monkeypatch) -> None:
    patch_engine_adapter(monkeypatch, target=0)

    results = curriculum.run(
        ["vision.handwriting.mnist==1.0.0"],
        model=SimpleModel(),
        max_epochs=2,
        trainer=trainer(),
    )

    assert results[0].node_id == "vision.handwriting.mnist"


def test_stage_failure_has_descriptive_error_and_prior_checkpoint(monkeypatch, tmp_path) -> None:
    patch_engine_adapter(monkeypatch, target=0)
    calls = []

    def failing_trainer(model, dataloader, epoch: int) -> float:
        calls.append(epoch)
        if len(calls) == 2:
            raise RuntimeError("simulated GPU OOM")
        return 0.1

    with pytest.raises(CurriculumStageError) as exc_info:
        curriculum.run(
            ["vision.handwriting.mnist", "vision.handwriting.fashion"],
            model=SimpleModel(),
            max_epochs=2,
            trainer=failing_trainer,
        )

    assert exc_info.value.stage_id == "vision.handwriting.fashion"
    assert "simulated GPU OOM" in str(exc_info.value)
    checkpoints = list((Path(tmp_path) / ".curriculum" / "checkpoints").glob("**/*.pt"))
    assert any("vision.handwriting.mnist" in str(path) for path in checkpoints)


def test_unknown_node_id_raises_immediately(monkeypatch) -> None:
    patch_engine_adapter(monkeypatch, target=0)

    with pytest.raises(CurriculumConfigError):
        curriculum.run(["vision.nonexistent.node"], model=SimpleModel())
