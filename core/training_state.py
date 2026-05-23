from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


STATE_SCHEMA_VERSION = "1.0.0"


class StateVersionError(RuntimeError):
    """Raised when a saved TrainingState uses an unsupported schema version."""


@dataclass
class TrainingState:
    """The full state carried across stages and runs."""

    run_id: str
    schema_version: str = STATE_SCHEMA_VERSION
    model_path: str | None = None
    optimizer_path: str | None = None
    replay_buffer_path: str | None = None
    memory_store_path: str | None = None
    completed_stages: list[str] = field(default_factory=list)
    stage_metrics: dict[str, dict] = field(default_factory=dict)
    capabilities_at_last_stage: list[str] = field(default_factory=list)
    custom: dict[str, Any] = field(default_factory=dict)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "state.json").open("w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, indent=2, sort_keys=True)
            handle.write("\n")

    @classmethod
    def load(cls, directory: Path) -> "TrainingState":
        with (directory / "state.json").open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        schema_version = payload.get("schema_version")
        if schema_version != STATE_SCHEMA_VERSION:
            raise StateVersionError(
                f"Unsupported training state schema version: {schema_version}"
            )
        return cls(**payload)


def training_state_dir(checkpoint_root: Path, run_id: str) -> Path:
    return checkpoint_root / run_id / "state"
