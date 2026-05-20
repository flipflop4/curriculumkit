from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StageResult:
    node_id: str
    node_version: str
    epochs_run: int
    final_metric: float
    threshold_met: bool
    metrics_history: list[dict]
    checkpoint_path: str | None
