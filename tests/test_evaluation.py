from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from core.evaluation import (
    EvaluationResult,
    Evaluator,
    METRIC_REGISTRY,
    REGRESSION_METRICS,
    register_metric,
)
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


# ---------------------------------------------------------------------------
# Metric registry — pure-function tests
# ---------------------------------------------------------------------------


def test_top_k_accuracy_k1_matches_accuracy() -> None:
    top_k = METRIC_REGISTRY["top_k_accuracy"]
    accuracy = METRIC_REGISTRY["accuracy"]
    predictions = [0, 1, 2, 1, 4]
    targets = [0, 1, 1, 1, 3]
    assert top_k(predictions, targets, k=1) == accuracy(predictions, targets)


def test_top_k_accuracy_k3_ge_k1() -> None:
    top_k = METRIC_REGISTRY["top_k_accuracy"]
    # When predictions are ranked lists, larger k can only help.
    predictions = [[0, 1, 2, 3], [4, 5, 6, 7], [2, 1, 0, 3]]
    targets = [2, 5, 0]
    assert top_k(predictions, targets, k=3) >= top_k(predictions, targets, k=1)


def test_f1_macro_balanced_two_class_equals_expected() -> None:
    f1_macro = METRIC_REGISTRY["f1_macro"]
    # Balanced 2-class, 2 correct in each class, 1 swap in each direction.
    # Per-class precision = recall = 2/3 -> F1 = 2/3. Macro mean = 2/3.
    predictions = [0, 0, 0, 1, 1, 1]
    targets = [0, 0, 1, 0, 1, 1]
    score = f1_macro(predictions, targets)
    assert abs(score - 2 / 3) < 1e-9


def test_mse_of_constant_prediction_equals_target_variance() -> None:
    mse = METRIC_REGISTRY["mse"]
    targets = [1.0, 2.0, 3.0, 4.0, 5.0]
    mean = sum(targets) / len(targets)
    expected_variance = sum((t - mean) ** 2 for t in targets) / len(targets)
    constant = [mean] * len(targets)
    assert abs(mse(constant, targets) - expected_variance) < 1e-9


# ---------------------------------------------------------------------------
# Evaluator wiring — kwargs and regression path
# ---------------------------------------------------------------------------


def test_metric_kwargs_plumbed_through_evaluator(node_spec: dict) -> None:
    spec = copy.deepcopy(node_spec)
    spec["evaluation"]["metric"] = "captured_k"
    spec["evaluation"]["metric_kwargs"] = {"k": 3}
    captured: dict = {}

    def capturing(predictions, targets, k: int = 5) -> float:
        captured["k"] = k
        return 1.0

    register_metric("captured_k", capturing)
    Evaluator(spec).evaluate(SequenceModel([0, 1]), dataloader([0, 1]))
    assert captured["k"] == 3


def test_metric_kwargs_absent_uses_default(node_spec: dict) -> None:
    spec = copy.deepcopy(node_spec)
    spec["evaluation"]["metric"] = "default_k"
    captured: dict = {}

    def default_k(predictions, targets, k: int = 7) -> float:
        captured["k"] = k
        return 1.0

    register_metric("default_k", default_k)
    Evaluator(spec).evaluate(SequenceModel([0, 1]), dataloader([0, 1]))
    assert captured["k"] == 7


def test_metric_kwargs_unknown_kwargs_are_dropped(node_spec: dict) -> None:
    """A metric without the kwarg in its signature must not blow up."""
    spec = copy.deepcopy(node_spec)
    spec["evaluation"]["metric"] = "no_kwargs"
    spec["evaluation"]["metric_kwargs"] = {"k": 3}

    def no_kwargs(predictions, targets) -> float:
        return 0.5

    register_metric("no_kwargs", no_kwargs)
    result = Evaluator(spec).evaluate(SequenceModel([0, 1]), dataloader([0, 1]))
    assert result.primary_score == 0.5


class RegressionDataset(Dataset):
    def __init__(self, targets: list[float]):
        self.targets = targets

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> dict:
        return {
            "observation": torch.tensor([float(index)]),
            "target": torch.tensor(self.targets[index], dtype=torch.float32),
        }


class RegressionModel(torch.nn.Module):
    def __init__(self, predictions: list[float]):
        super().__init__()
        self.predictions = predictions
        self.offset = 0

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.zeros(batch_size, dtype=torch.float32)
        for row in range(batch_size):
            out[row] = self.predictions[self.offset + row]
        self.offset += batch_size
        return out


def regression_dataloader(targets: list[float]) -> DataLoader:
    return DataLoader(RegressionDataset(targets), batch_size=2)


def test_mse_regression_path_does_not_argmax(node_spec: dict) -> None:
    """Multi-dim output goes through argmax for classification, but for
    regression metrics raw float predictions must be passed through."""
    spec = copy.deepcopy(node_spec)
    spec["evaluation"]["metric"] = "mse"
    spec["evaluation"]["threshold"] = 0.0
    spec["task"] = "regression"

    targets = [1.5, 2.5, 3.5, 4.5]
    model = RegressionModel([1.0, 2.0, 3.0, 4.0])
    result = Evaluator(spec).evaluate(
        model,
        regression_dataloader(targets),
        store_predictions=True,
    )

    # Each prediction is off by 0.5 — MSE = 0.25.
    assert abs(result.primary_score - 0.25) < 1e-6
    # Predictions must be floats, not coerced to ints by argmax/long cast.
    assert all(isinstance(p, float) for p in result.raw_predictions)
    assert "mse" in REGRESSION_METRICS
