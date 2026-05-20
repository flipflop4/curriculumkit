from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft7Validator, ValidationError

from core.exceptions import CurriculumConfigError


ROOT = Path(__file__).resolve().parents[1]


def split_version_pin(stage_id: str) -> tuple[str, str | None]:
    if "==" not in stage_id:
        return stage_id, None
    node_id, version = stage_id.split("==", 1)
    return node_id, version


def node_path_for(node_id: str) -> Path:
    parts = node_id.split(".")
    if len(parts) < 2:
        raise CurriculumConfigError(f"Invalid node id '{node_id}'")
    return ROOT / "nodes" / parts[0] / f"{'.'.join(parts[1:])}.json"


def load_node(stage_id: str) -> dict:
    node_id, pinned_version = split_version_pin(stage_id)
    path = node_path_for(node_id)
    if not path.exists():
        raise CurriculumConfigError(f"Node file not found for '{node_id}'")

    try:
        with (ROOT / "nodes" / "schema.json").open("r", encoding="utf-8") as handle:
            schema = json.load(handle)
        with path.open("r", encoding="utf-8") as handle:
            node = json.load(handle)
        Draft7Validator(schema).validate(node)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise CurriculumConfigError(f"Invalid node '{node_id}': {exc}") from exc

    if pinned_version is not None and node["version"] != pinned_version:
        raise CurriculumConfigError(
            f"Node '{node_id}' version {node['version']} does not match pin {pinned_version}"
        )
    return node
