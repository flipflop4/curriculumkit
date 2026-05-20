from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from jsonschema import Draft7Validator, ValidationError

from adapters.registry import ADAPTER_REGISTRY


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


def validate_node_report(path: Path, check_url: bool = True) -> tuple[int, list[str]]:
    path = Path(path)
    lines = [f"Validating {path}..."]
    passed = 0
    warnings = 0
    errors = 0

    try:
        schema = load_json(SCHEMA_PATH)
        node = load_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        return 1, lines + [f"  ✗ {exc}"]

    schema_errors = sorted(
        Draft7Validator(schema).iter_errors(node),
        key=lambda error: list(error.absolute_path),
    )
    if schema_errors:
        errors += len(schema_errors)
        for error in schema_errors:
            lines.append(f"  ✗ {format_error(error)}")
    else:
        passed += 1
        lines.append("  ✓ Schema valid")

    adapter = node.get("dataset_adapter")
    if adapter in ADAPTER_REGISTRY:
        passed += 1
        lines.append(f"  ✓ Adapter '{adapter}' is registered")
    else:
        warnings += 1
        lines.append(f"  ⚠ Adapter '{adapter}' is not registered")

    if check_url and node.get("dataset_source"):
        url_warning = _check_dataset_source(node["dataset_source"])
        if url_warning is None:
            passed += 1
            lines.append("  ✓ dataset_source URL reachable")
        else:
            warnings += 1
            lines.append(f"  ⚠ {url_warning}")

    summary = f"  {passed} checks passed"
    if warnings:
        summary += f", {warnings} warning{'s' if warnings != 1 else ''}"
    if errors:
        summary += f", {errors} error{'s' if errors != 1 else ''}"
    lines.append(summary)
    return (1 if errors else 0), lines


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
    code, lines = validate_node_report(path)
    stream = sys.stderr if code else sys.stdout
    print("\n".join(lines), file=stream)
    return code


def _check_dataset_source(url: str) -> str | None:
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            status = response.status
    except urllib.error.HTTPError as exc:
        return f"dataset_source URL returned {exc.code} — check the URL"
    except OSError as exc:
        return f"dataset_source URL could not be reached — {exc}"
    if status >= 400:
        return f"dataset_source URL returned {status} — check the URL"
    return None


if __name__ == "__main__":
    raise SystemExit(main())
