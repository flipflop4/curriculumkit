from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from core.checkpoint import load_checkpoint
from core.engine import CurriculumEngine
from core.evaluation import EvaluationResult
from core.exceptions import CurriculumConfigError, CurriculumStageError
from core.node_loader import load_node


class FixedDataset(Dataset):
    def __init__(self, size: int = 8, target: int = 0):
        self.size = size
        self.target = target

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> dict:
        return {
            "observation": torch.ones(784),
            "target": torch.tensor(self.target, dtype=torch.long),
            "metadata": {"index": index},
        }


class FakeAdapter:
    def __init__(self, node_spec: dict, target: int = 0):
        self.node_spec = node_spec
        self.target = target
        self.cleaned = False

    def get_dataloader(self, split: str, batch_size: int = 32, shuffle: bool = True):
        return DataLoader(FixedDataset(target=self.target), batch_size=batch_size)

    def cleanup(self) -> None:
        self.cleaned = True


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


def trainer_with_loss(loss: float = 0.1):
    def trainer(model, dataloader, epoch: int) -> float:
        with torch.no_grad():
            model.linear.bias[0] += 0.01
        return loss

    return trainer


def engine_with_adapter(monkeypatch, target: int = 0) -> CurriculumEngine:
    engine = CurriculumEngine()
    monkeypatch.setattr(
        engine,
        "_get_adapter",
        lambda node_spec, **kwargs: FakeAdapter(node_spec, target=target),
    )
    return engine


def test_engine_advances_when_threshold_met(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = engine_with_adapter(monkeypatch, target=0)

    results = engine.run(
        ["vision.handwriting.mnist", "vision.handwriting.fashion"],
        model=SimpleModel(),
        progression_threshold=0.9,
        max_epochs=3,
        trainer=trainer_with_loss(),
    )

    assert [result.node_id for result in results] == [
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
    ]
    assert all(result.threshold_met for result in results)


def test_engine_advances_after_max_epochs_when_threshold_not_met(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = engine_with_adapter(monkeypatch, target=1)

    results = engine.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        progression_threshold=0.9,
        max_epochs=2,
        trainer=trainer_with_loss(),
    )

    assert results[0].epochs_run == 2
    assert results[0].threshold_met is False
    assert isinstance(results[0].evaluation, EvaluationResult)


def test_model_weights_carry_forward_between_stages(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    model = SimpleModel()
    engine = engine_with_adapter(monkeypatch, target=1)

    results = engine.run(
        ["vision.handwriting.mnist", "vision.handwriting.fashion"],
        model=model,
        progression_threshold=1.1,
        max_epochs=1,
        trainer=trainer_with_loss(),
    )

    first_state, _ = load_checkpoint(results[0].checkpoint_path)
    second_state, _ = load_checkpoint(results[1].checkpoint_path)
    assert second_state["linear.bias"][0] > first_state["linear.bias"][0]


def test_stage_result_records_threshold_status(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = engine_with_adapter(monkeypatch, target=0)

    met = engine.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        progression_threshold=0.9,
        max_epochs=1,
        trainer=trainer_with_loss(),
    )[0]

    engine = engine_with_adapter(monkeypatch, target=1)
    missed = engine.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        progression_threshold=0.9,
        max_epochs=1,
        trainer=trainer_with_loss(),
    )[0]

    assert met.threshold_met is True
    assert missed.threshold_met is False


def test_metrics_history_has_one_entry_per_epoch(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = engine_with_adapter(monkeypatch, target=1)

    result = engine.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        progression_threshold=1.1,
        max_epochs=3,
        trainer=trainer_with_loss(),
    )[0]

    assert result.metrics_history == [
        {"epoch": 1, "train_loss": 0.1, "val_metric": 0.0},
        {"epoch": 2, "train_loss": 0.1, "val_metric": 0.0},
        {"epoch": 3, "train_loss": 0.1, "val_metric": 0.0},
    ]


def test_stage_exception_raises_curriculum_stage_error(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = engine_with_adapter(monkeypatch)

    def bad_trainer(model, dataloader, epoch: int) -> float:
        raise RuntimeError("boom")

    with pytest.raises(CurriculumStageError) as exc_info:
        engine.run(
            ["vision.handwriting.mnist"],
            model=SimpleModel(),
            max_epochs=1,
            trainer=bad_trainer,
        )

    assert exc_info.value.stage_id == "vision.handwriting.mnist"
    assert exc_info.value.epoch == 0
    assert "boom" in str(exc_info.value)


def test_checkpoint_file_written_after_completed_stage(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = engine_with_adapter(monkeypatch)

    result = engine.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        max_epochs=1,
        trainer=trainer_with_loss(),
    )[0]

    assert result.checkpoint_path is not None
    assert Path(result.checkpoint_path).exists()


def test_load_checkpoint_restores_weights(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    model = SimpleModel()
    engine = engine_with_adapter(monkeypatch)

    result = engine.run(
        ["vision.handwriting.mnist"],
        model=model,
        max_epochs=1,
        trainer=trainer_with_loss(),
    )[0]

    state_dict, stage_result = load_checkpoint(result.checkpoint_path)
    assert torch.equal(state_dict["linear.bias"], model.state_dict()["linear.bias"])
    assert stage_result.node_id == "vision.handwriting.mnist"


def test_save_checkpoints_false_skips_files(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = engine_with_adapter(monkeypatch)

    result = engine.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        max_epochs=1,
        trainer=trainer_with_loss(),
        save_checkpoints=False,
        trace_dir=False,
    )[0]

    assert result.checkpoint_path is None
    checkpoint_root = tmp_path / ".curriculum" / "checkpoints" / engine.last_run_id
    assert not list(checkpoint_root.glob("*.pt"))
    assert (checkpoint_root / "state" / "state.json").exists()


def test_save_checkpoints_last_keeps_only_final_stage(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = engine_with_adapter(monkeypatch)

    results = engine.run(
        ["vision.handwriting.mnist", "vision.handwriting.fashion"],
        model=SimpleModel(),
        progression_threshold=0.9,
        max_epochs=1,
        trainer=trainer_with_loss(),
        save_checkpoints="last",
    )

    assert not Path(results[0].checkpoint_path).exists()
    assert Path(results[1].checkpoint_path).exists()


def test_checkpoint_dir_override(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = engine_with_adapter(monkeypatch)
    checkpoint_dir = tmp_path / "ckpts"

    result = engine.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        max_epochs=1,
        trainer=trainer_with_loss(),
        checkpoint_dir=checkpoint_dir,
    )[0]

    assert Path(result.checkpoint_path).is_relative_to(checkpoint_dir)


def test_on_epoch_end_and_run_complete_callbacks(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = engine_with_adapter(monkeypatch, target=1)
    epochs = []
    completed = []

    def on_epoch(model, stage_id, epoch, metrics):
        epochs.append((stage_id, epoch, metrics["train_loss"]))
        return model

    def on_complete(results, context):
        completed.append((len(results), context["error"], context["run_id"]))

    engine.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        progression_threshold=1.1,
        max_epochs=2,
        trainer=trainer_with_loss(),
        on_epoch_end=on_epoch,
        on_run_complete=on_complete,
    )

    assert epochs == [
        ("vision.handwriting.mnist", 1, 0.1),
        ("vision.handwriting.mnist", 2, 0.1),
    ]
    assert completed[0][0] == 1
    assert completed[0][1] is None
    assert completed[0][2] == engine.last_run_id


def test_cleanup_after_stage_calls_adapter_cleanup(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    adapters = []
    engine = CurriculumEngine()

    def build_adapter(node_spec, **kwargs):
        adapter = FakeAdapter(node_spec)
        adapters.append(adapter)
        return adapter

    monkeypatch.setattr(engine, "_get_adapter", build_adapter)
    engine.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        max_epochs=1,
        trainer=trainer_with_loss(),
        cleanup_datasets="after_stage",
    )

    assert adapters[0].cleaned is True


def test_trace_and_list_runs(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = engine_with_adapter(monkeypatch)

    engine.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        max_epochs=1,
        trainer=trainer_with_loss(),
    )

    trace = tmp_path / ".curriculum" / "checkpoints" / "runs" / engine.last_run_id / "trace.jsonl"
    assert trace.exists()
    assert any('"event": "epoch"' in line for line in trace.read_text().splitlines())
    assert engine.last_run_id in {row["run_id"] for row in __import__("curriculumkit").list_runs()}


def test_progression_threshold_list_length_validation(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = engine_with_adapter(monkeypatch)

    with pytest.raises(CurriculumConfigError, match="list length"):
        engine.run(
            ["vision.handwriting.mnist"],
            model=SimpleModel(),
            max_epochs=1,
            progression_threshold=[0.5, 0.5],
        )


def test_engine_uses_configured_data_root(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    configured = tmp_path / "datasets"
    cli_config = __import__("sdk.config", fromlist=["set_config_value"])
    cli_config.set_config_value("data_root", str(configured))
    seen_kwargs = []
    engine = CurriculumEngine()

    def build_adapter(node_spec, **kwargs):
        seen_kwargs.append(kwargs)
        return FakeAdapter(node_spec)

    monkeypatch.setattr(engine, "_get_adapter", build_adapter)
    engine.run(
        ["vision.handwriting.mnist"],
        model=SimpleModel(),
        max_epochs=1,
        trainer=trainer_with_loss(),
        trace_dir=False,
    )

    assert seen_kwargs[0]["data_root"] == str(configured)


def test_unknown_metric_raises_config_error(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = CurriculumEngine()

    def fake_load_node(stage_ref: str) -> dict:
        node = load_node(stage_ref)
        node["evaluation"]["metric"] = "unknown_metric"
        return node

    monkeypatch.setattr("core.engine.load_node", fake_load_node)
    monkeypatch.setattr(
        engine,
        "_get_adapter",
        lambda node_spec, **kwargs: FakeAdapter(node_spec),
    )

    with pytest.raises(CurriculumConfigError, match="Unknown metric"):
        engine.run(
            ["vision.handwriting.mnist"],
            model=SimpleModel(),
            max_epochs=1,
            trainer=trainer_with_loss(),
        )


def test_callback_return_model_is_used_for_next_stage(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    engine = engine_with_adapter(monkeypatch)
    replacement = SimpleModel()
    seen_models = []
    callback_stages = []

    def callback(model, stage_id, metrics):
        callback_stages.append(stage_id)
        assert metrics["threshold_met"] is True
        if stage_id != "vision.handwriting.mnist":
            return model
        return {"model": replacement}

    def observing_trainer(model, dataloader, epoch: int) -> float:
        seen_models.append(model)
        return 0.1

    engine.run(
        ["vision.handwriting.mnist", "vision.handwriting.fashion"],
        model=SimpleModel(),
        progression_threshold=0.9,
        max_epochs=1,
        trainer=observing_trainer,
        on_stage_complete=callback,
    )

    assert seen_models[1] is replacement
    assert callback_stages == ["vision.handwriting.mnist", "vision.handwriting.fashion"]
