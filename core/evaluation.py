from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable

from core.exceptions import CurriculumConfigError


@dataclass
class EvaluationResult:
    node_id: str
    node_version: str
    split: str
    primary_metric: str
    primary_score: float
    threshold: float
    threshold_met: bool
    competencies: dict[str, float]
    raw_predictions: list | None
    num_samples: int
    evaluation_seconds: float


def _compute_accuracy(predictions, targets) -> float:
    if len(targets) == 0:
        return 0.0
    correct = sum(int(pred == target) for pred, target in zip(predictions, targets))
    return correct / len(targets)


METRIC_REGISTRY: dict[str, Callable] = {
    "accuracy": _compute_accuracy,
}


def register_metric(name: str, fn: Callable):
    """Allow SDK contributors to register custom metrics."""
    METRIC_REGISTRY[name] = fn


class Evaluator:
    def __init__(self, node_spec: dict):
        self.node_spec = node_spec

    def evaluate(
        self,
        model,
        dataloader,
        split: str = "val",
        store_predictions: bool = False,
    ) -> EvaluationResult:
        import torch

        metric = self.node_spec["evaluation"]["metric"]
        metric_fn = METRIC_REGISTRY.get(metric)
        if metric_fn is None:
            raise CurriculumConfigError(f"Unknown metric '{metric}'")

        started = perf_counter()
        model.eval()
        predictions: list = []
        targets: list = []

        with torch.no_grad():
            for batch in dataloader:
                output = model(batch["observation"])
                if hasattr(output, "ndim") and output.ndim > 1:
                    batch_predictions = output.argmax(dim=1)
                else:
                    batch_predictions = output

                predictions.extend(_to_list(batch_predictions))
                targets.extend(_to_list(batch["target"]))

        score = float(metric_fn(predictions, targets))
        threshold = float(self.node_spec["evaluation"]["threshold"])
        return EvaluationResult(
            node_id=self.node_spec["id"],
            node_version=self.node_spec["version"],
            split=split,
            primary_metric=metric,
            primary_score=score,
            threshold=threshold,
            threshold_met=score >= threshold,
            competencies={},
            raw_predictions=predictions if store_predictions else None,
            num_samples=len(targets),
            evaluation_seconds=perf_counter() - started,
        )


def _to_list(value) -> list:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        return value
    return [value]
