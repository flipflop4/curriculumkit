from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from core.evaluation import EvaluationResult, Evaluator, register_metric
from core.exceptions import CurriculumConfigError


ROOT = Path(__file__).resolve().parents[1]


class EvalDataset(Dataset):
    def __init__(self, targets: list[int]):
        self.targets = targets

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> dict:
        return {
            "observation": torch.tensor([float(index)]),
            "target": torch.tensor(self.targets[index], dtype=torch.long),
        }


class SequenceModel(torch.nn.Module):
    def __init__(self, predictions: list[int]):
        super().__init__()
        self.predictions = predictions
        self.offset = 0

    def forward(self, x):
        batch_size = x.shape[0]
        logits = torch.zeros(batch_size, 10)
        for row in range(batch_size):
            pred = self.predictions[self.offset + row]
            logits[row, pred] = 1.0
        self.offset += batch_size
        return logits


@pytest.fixture()
def node_spec() -> dict:
    with (ROOT / "nodes" / "vision" / "handwriting.mnist.json").open(
        "r", encoding="utf-8"
    ) as handle:
        return json.load(handle)


def dataloader(targets: list[int]) -> DataLoader:
    return DataLoader(EvalDataset(targets), batch_size=2)


def test_evaluator_returns_evaluation_result_structure(node_spec: dict) -> None:
    result = Evaluator(node_spec).evaluate(
        SequenceModel([0, 1]), dataloader([0, 1])
    )

    assert isinstance(result, EvaluationResult)
    assert result.node_id == "vision.handwriting.mnist"
    assert result.primary_metric == "accuracy"


def test_threshold_met_true_when_score_reaches_threshold(node_spec: dict) -> None:
    result = Evaluator(node_spec).evaluate(
        SequenceModel([0, 1]), dataloader([0, 1])
    )

    assert result.threshold_met is True


def test_threshold_met_false_when_score_below_threshold(node_spec: dict) -> None:
    result = Evaluator(node_spec).evaluate(
        SequenceModel([0, 0]), dataloader([1, 1])
    )

    assert result.threshold_met is False


def test_competencies_reserved_empty_dict(node_spec: dict) -> None:
    result = Evaluator(node_spec).evaluate(
        SequenceModel([0]), dataloader([0])
    )

    assert result.competencies == {}


def test_num_samples_matches_dataloader_samples(node_spec: dict) -> None:
    result = Evaluator(node_spec).evaluate(
        SequenceModel([0, 1, 2]), dataloader([0, 1, 2])
    )

    assert result.num_samples == 3


def test_evaluation_seconds_is_positive_float(node_spec: dict) -> None:
    result = Evaluator(node_spec).evaluate(
        SequenceModel([0]), dataloader([0])
    )

    assert isinstance(result.evaluation_seconds, float)
    assert result.evaluation_seconds > 0


def test_unknown_metric_raises_config_error(node_spec: dict) -> None:
    spec = copy.deepcopy(node_spec)
    spec["evaluation"]["metric"] = "unknown_metric"

    with pytest.raises(CurriculumConfigError, match="Unknown metric"):
        Evaluator(spec).evaluate(SequenceModel([0]), dataloader([0]))


def test_register_metric_registers_and_calls_custom_function(node_spec: dict) -> None:
    spec = copy.deepcopy(node_spec)
    spec["evaluation"]["metric"] = "f1"
    called = {}

    def fake_f1(predictions, targets) -> float:
        called["args"] = (predictions, targets)
        return 0.75

    register_metric("f1", fake_f1)

    result = Evaluator(spec).evaluate(SequenceModel([1, 1]), dataloader([0, 1]))

    assert called["args"] == ([1, 1], [0, 1])
    assert result.primary_score == 0.75


def test_store_predictions_true_populates_raw_predictions(node_spec: dict) -> None:
    result = Evaluator(node_spec).evaluate(
        SequenceModel([0, 1]),
        dataloader([0, 1]),
        store_predictions=True,
    )

    assert result.raw_predictions == [0, 1]


def test_store_predictions_false_leaves_raw_predictions_none(node_spec: dict) -> None:
    result = Evaluator(node_spec).evaluate(
        SequenceModel([0, 1]),
        dataloader([0, 1]),
        store_predictions=False,
    )

    assert result.raw_predictions is None
