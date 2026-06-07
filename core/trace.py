from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


DEVELOPMENTAL_TRACE_EVENT_FIELDS = {
    "checkpoint_metric": ("type", "ts", "run_id", "stage", "step", "metric", "value"),
    "surprise": ("type", "ts", "run_id", "stage", "step", "sample_id", "surprise_value"),
    "memory_write": ("type", "ts", "run_id", "stage", "step", "provenance", "content_hash"),
    "memory_read": ("type", "ts", "run_id", "stage", "step", "query_hash", "k", "hit_count"),
    "routing_summary": (
        "type",
        "ts",
        "run_id",
        "stage",
        "step",
        "experts_active",
        "weights",
        "entropy",
    ),
    "expert_event": ("type", "ts", "run_id", "stage", "step", "kind", "expert_ids"),
    "capability_check": ("type", "ts", "run_id", "stage", "required", "present", "missing"),
    "self_correction": (
        "type",
        "ts",
        "run_id",
        "stage",
        "step",
        "sample_id",
        "from_prediction",
        "to_prediction",
        "reason",
    ),
    "developmental_curve_point": (
        "type",
        "ts",
        "run_id",
        "stage",
        "checkpoint",
        "metric",
        "value",
        "expected_shape",
    ),
}

EXPERT_EVENT_KINDS = {"spawn", "prune", "merge", "freeze"}


class TraceWriter:
    def __init__(self, path: str | Path, append: bool = False, run_id: str | None = None):
        self.path = Path(path).expanduser()
        self.run_id = run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a" if append else "w", encoding="utf-8")

    def write(self, event: str, **payload: Any) -> None:
        row = {
            "event": event,
            "timestamp_iso": _now(),
            **_jsonable(payload),
        }
        self._write_row(row)

    def write_developmental(self, event_type: str, **payload: Any) -> None:
        if event_type not in DEVELOPMENTAL_TRACE_EVENT_FIELDS:
            raise ValueError(f"Unknown developmental trace event type: {event_type}")
        if self.run_id is None:
            raise ValueError("Developmental trace events require trace.run_id.")
        row = {
            "type": event_type,
            "ts": _now(),
            "run_id": self.run_id,
            **_jsonable(payload),
        }
        self._write_row(row)

    def start_run(self, run_id: str, config: dict) -> None:
        self.run_id = run_id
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

    def _write_row(self, row: dict) -> None:
        self._handle.write(json.dumps(row, sort_keys=True) + "\n")
        self._handle.flush()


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
    run_start = next((row for row in rows if row.get("event") == "run_start"), None)
    run_end = next((row for row in reversed(rows) if row.get("event") == "run_end"), None)
    stages = [
        row["stage_id"]
        for row in rows
        if row.get("event") == "stage_start"
    ]
    run_id = run_start.get("run_id") if run_start else Path(path).parent.name
    return {
        "run_id": run_id,
        "started_at": run_start.get("timestamp_iso") if run_start else None,
        "stages": stages,
        "success": run_end.get("success") if run_end else None,
    }


def _now() -> str:
    return datetime.now(UTC).isoformat()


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
