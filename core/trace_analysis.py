from __future__ import annotations

from pathlib import Path

from core.trace import read_trace


def developmental_curve(trace_path: Path, stage: str, metric: str) -> list[tuple[int, float]]:
    """Return sorted (checkpoint, value) pairs for a stage and metric."""
    points: dict[int, float] = {}
    for row in read_trace(trace_path):
        if row.get("type") != "developmental_curve_point":
            continue
        if row.get("stage") != stage or row.get("metric") != metric:
            continue
        points[int(row["checkpoint"])] = float(row["value"])
    return sorted(points.items())
