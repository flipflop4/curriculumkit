from __future__ import annotations

import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from jsonschema import Draft7Validator, ValidationError

from adapters.registry import ADAPTER_REGISTRY
from core.introspection import INTROSPECTION_PROTOCOLS


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "nodes" / "schema.json"
INTROSPECTION_CAPABILITIES = set(INTROSPECTION_PROTOCOLS)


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

    discipline_errors, discipline_warnings = validate_developmental_discipline(node)
    if discipline_errors:
        errors += len(discipline_errors)
        for error in discipline_errors:
            lines.append(f"  ✗ {error}")
    elif node.get("category") == "developmental":
        passed += 1
        lines.append("  ✓ Developmental discipline valid")
    if discipline_warnings:
        warnings += len(discipline_warnings)
        for warning in discipline_warnings:
            lines.append(f"  ⚠ {warning}")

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
            lines.append("  ✓ dataset_source valid")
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


def validate_developmental_discipline(node: dict) -> tuple[list[str], list[str]]:
    if node.get("category") != "developmental":
        return [], []

    node_id = node.get("id", "<unknown>")
    errors: list[str] = []
    warnings: list[str] = []

    def add_error(field: str, message: str) -> None:
        errors.append(f"{node_id}.{field}: {message}")

    def require_non_empty_string(field: str) -> None:
        value = node.get(field)
        if not isinstance(value, str) or not value.strip():
            add_error(field, "developmental nodes require a non-empty string")

    require_non_empty_string("loop")
    require_non_empty_string("knowledge_domain")
    require_non_empty_string("induced_capability")
    require_non_empty_string("shortcut_risk")
    require_non_empty_string("regression_probe")

    expected_curve = node.get("expected_curve")
    if not isinstance(expected_curve, dict):
        add_error("expected_curve", "developmental nodes require an object")
    else:
        if not expected_curve.get("metric"):
            add_error("expected_curve.metric", "developmental nodes require a metric")
        if not expected_curve.get("shape"):
            add_error("expected_curve.shape", "developmental nodes require a shape")

    if not node.get("near_train") and not node.get("far_transfer"):
        add_error(
            "near_train",
            "developmental nodes require at least one of near_train or far_transfer",
        )

    for capability in node.get("introspection_required", []):
        if capability not in INTROSPECTION_CAPABILITIES:
            add_error(
                "introspection_required",
                f"unknown introspection capability '{capability}'",
            )

    regression_probe = node.get("regression_probe")
    if isinstance(regression_probe, str) and regression_probe.strip():
        probe_path = _node_path_for(regression_probe)
        if not probe_path.exists():
            warnings.append(
                f"{node_id}.regression_probe: node '{regression_probe}' does not exist yet"
            )

    return errors, warnings


def _node_path_for(node_id: str) -> Path:
    parts = node_id.split(".")
    if len(parts) < 2:
        return ROOT / "nodes" / "__invalid__.json"
    return ROOT / "nodes" / parts[0] / f"{'.'.join(parts[1:])}.json"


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
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "urn":
        if not url.startswith("urn:curriculumkit:"):
            return "dataset_source URN should use the urn:curriculumkit namespace"
        return None
    if parsed.scheme not in {"http", "https"}:
        return "dataset_source must be an http(s) URL or urn:curriculumkit internal source"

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
