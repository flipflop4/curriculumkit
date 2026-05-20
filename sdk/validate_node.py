from __future__ import annotations

import json
import sys
from pathlib import Path

from jsonschema import Draft7Validator, ValidationError


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "nodes" / "schema.json"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_node(path: Path) -> dict:
    schema = load_json(SCHEMA_PATH)
    node = load_json(path)
    Draft7Validator.check_schema(schema)
    Draft7Validator(schema).validate(node)
    return node


def format_error(error: ValidationError) -> str:
    field_path = ".".join(str(part) for part in error.absolute_path)
    location = field_path or "<root>"
    return f"{location}: {error.message}"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("Usage: python -m sdk.validate_node <path>", file=sys.stderr)
        return 2

    path = Path(args[0])
    try:
        node = validate_node(path)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        if isinstance(exc, ValidationError):
            message = format_error(exc)
        else:
            message = str(exc)
        print(f"Node validation failed: {message}", file=sys.stderr)
        return 1

    print(f"✓ {node['id']}@{node['version']} is valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
