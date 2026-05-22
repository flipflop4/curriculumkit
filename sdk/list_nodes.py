from __future__ import annotations

import json

from jsonschema import Draft7Validator

from sdk.validate_node import ROOT, format_error, load_json


def list_nodes_report(
    modality: str | None = None,
    task: str | None = None,
    output_format: str = "table",
) -> tuple[int, list[str]]:
    schema = load_json(ROOT / "nodes" / "schema.json")
    validator = Draft7Validator(schema)
    nodes: list[dict] = []
    errors: list[str] = []

    for path in sorted((ROOT / "nodes").glob("**/*.json")):
        if path.name == "schema.json":
            continue
        node = load_json(path)
        schema_errors = sorted(
            validator.iter_errors(node),
            key=lambda error: list(error.absolute_path),
        )
        if schema_errors:
            errors.extend(f"{path}: {format_error(error)}" for error in schema_errors)
            continue
        if modality and node.get("modality") != modality:
            continue
        if task and node.get("task") != task:
            continue
        nodes.append(node)

    if errors:
        return 1, errors
    if output_format == "json":
        return 0, [json.dumps(nodes, indent=2)]
    return 0, _table(nodes)


def _table(nodes: list[dict]) -> list[str]:
    rows = [["ID", "Version", "Modality", "Task", "Difficulty"]]
    rows.extend(
        [
            node["id"],
            node["version"],
            node["modality"],
            node["task"],
            str(node["difficulty"]),
        ]
        for node in nodes
    )
    widths = [max(len(row[index]) for row in rows) for index in range(len(rows[0]))]
    return [
        " | ".join(value.ljust(widths[index]) for index, value in enumerate(row))
        for row in rows
    ]
