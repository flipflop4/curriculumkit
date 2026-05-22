from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class TraceWriter:
    def __init__(self, path: str | Path, append: bool = False):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a" if append else "w", encoding="utf-8")

    def write(self, event: str, **payload: Any) -> None:
        row = {
            "event": event,
            "timestamp_iso": datetime.now(UTC).isoformat(),
            **_jsonable(payload),
        }
        self._handle.write(json.dumps(row, sort_keys=True) + "\n")
        self._handle.flush()

    def start_run(self, run_id: str, config: dict) -> None:
        self.write("run_start", run_id=run_id, config=config)

    def start_stage(self, stage_index: int, stage_id: str, node_version: str) -> None:
        self.write(
            "stage_start",
            stage_index=stage_index,
            stage_id=stage_id,
            node_version=node_version,
        )

    def epoch(
        self,
        stage_id: str,
        epoch: int,
        train_loss: float,
        val_metric: str,
        val_score: float,
        threshold_met: bool,
    ) -> None:
        self.write(
            "epoch",
            stage_id=stage_id,
            epoch=epoch,
            train_loss=train_loss,
            val_metric=val_metric,
            val_score=val_score,
            threshold_met=threshold_met,
        )

    def end_stage(self, stage_id: str, threshold_met: bool, epochs_run: int, evaluation_seconds: float) -> None:
        self.write(
            "stage_end",
            stage_id=stage_id,
            threshold_met=threshold_met,
            epochs_run=epochs_run,
            evaluation_seconds=evaluation_seconds,
        )

    def end_run(self, success: bool, error: str | None = None) -> None:
        self.write("run_end", success=success, error=error)

    def close(self) -> None:
        self._handle.close()


def read_trace(path: str | Path) -> list[dict]:
    trace_path = Path(path).expanduser()
    if not trace_path.exists():
        return []
    rows = []
    with trace_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarise_trace(path: str | Path) -> dict | None:
    rows = read_trace(path)
    if not rows:
        return None
    run_start = next((row for row in rows if row["event"] == "run_start"), None)
    run_end = next((row for row in reversed(rows) if row["event"] == "run_end"), None)
    stages = [
        row["stage_id"]
        for row in rows
        if row["event"] == "stage_start"
    ]
    run_id = run_start.get("run_id") if run_start else Path(path).parent.name
    return {
        "run_id": run_id,
        "started_at": run_start.get("timestamp_iso") if run_start else None,
        "stages": stages,
        "success": run_end.get("success") if run_end else None,
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if callable(value):
        return repr(value)
    try:
        json.dumps(value)
    except TypeError:
        return repr(value)
    return value
