from __future__ import annotations

import json
from pathlib import Path


TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "node_template.json"


def create_node(
    modality: str,
    node_id: str,
    out: str | Path,
    task: str = "classification",
    difficulty: float = 0.5,
    param_transforms: bool = False,
    force: bool = False,
) -> Path:
    if not 0 <= difficulty <= 1:
        raise ValueError("difficulty must be in [0, 1]")
    with TEMPLATE_PATH.open("r", encoding="utf-8") as handle:
        template = json.load(handle)

    node = _strip_notes(template)
    node["modality"] = modality
    node["id"] = node_id
    node["task"] = task
    node["difficulty"] = difficulty
    if param_transforms:
        node["transforms"] = [{"name": item} for item in node.get("transforms", [])]

    out_path = Path(out)
    if out_path.exists() and not force:
        raise FileExistsError(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(node, handle, indent=2)
        handle.write("\n")
    return out_path


def _strip_notes(value):
    if isinstance(value, dict):
        return {
            key: _strip_notes(item)
            for key, item in value.items()
            if key != "__note" and not key.endswith("__note")
        }
    if isinstance(value, list):
        return [_strip_notes(item) for item in value]
    return value
