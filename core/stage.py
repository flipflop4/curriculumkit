from __future__ import annotations

from dataclasses import dataclass

from core.evaluation import EvaluationResult


@dataclass
class StageResult:
    node_id: str
    node_version: str
    epochs_run: int
    threshold_met: bool
    metrics_history: list[dict]
    evaluation: EvaluationResult
    checkpoint_path: str | None
