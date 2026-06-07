from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TransferRow:
    condition: str
    seed: int
    score: float
    metric: str = "accuracy"
    threshold_met: bool = False


def summarize_transfer(rows: list[TransferRow]) -> dict[str, dict[str, float]]:
    groups: dict[str, list[TransferRow]] = {}
    for row in rows:
        groups.setdefault(row.condition, []).append(row)
    summary: dict[str, dict[str, float]] = {}
    for condition, group in groups.items():
        scores = torch.tensor([row.score for row in group], dtype=torch.float32)
        summary[condition] = {
            "n": float(len(group)),
            "score_mean": float(scores.mean().item()),
            "score_std": float(scores.std(unbiased=False).item()),
            "threshold_rate": sum(row.threshold_met for row in group) / len(group),
        }
    return summary


def transfer_delta(
    summary: dict[str, dict[str, float]],
    condition: str,
    baseline: str = "cold",
) -> float:
    return summary[condition]["score_mean"] - summary[baseline]["score_mean"]
