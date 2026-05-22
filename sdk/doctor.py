from __future__ import annotations

import shutil
import sys
from importlib.metadata import version
from pathlib import Path

from adapters.registry import ADAPTER_REGISTRY
from sdk.config import resolve_checkpoint_dir, resolve_data_root
from sdk.validate_node import ROOT


def doctor_report() -> tuple[int, list[str]]:
    lines = ["Check | Status | Detail"]
    errors = 0
    warnings = 0

    def add(name: str, status: str, detail: str) -> None:
        nonlocal errors, warnings
        if status == "ERROR":
            errors += 1
        elif status == "WARN":
            warnings += 1
        lines.append(f"{name} | {status} | {detail}")

    add("Python", "OK" if sys.version_info >= (3, 10) else "WARN", sys.version.split()[0])
    try:
        import torch

        cuda = torch.cuda.is_available()
        detail = f"{torch.__version__}; cuda={cuda}"
        if cuda:
            detail += f"; device={torch.cuda.get_device_name(0)}"
        add("torch", "OK", detail)
    except Exception as exc:
        add("torch", "ERROR", str(exc))

    try:
        import torchvision

        add("torchvision", "OK", torchvision.__version__)
    except Exception as exc:
        add("torchvision", "ERROR", str(exc))

    try:
        import jsonschema  # noqa: F401

        add("jsonschema", "OK", version("jsonschema"))
    except Exception as exc:
        add("jsonschema", "ERROR", str(exc))

    data_path = Path(resolve_data_root()).expanduser()
    checkpoint_path = Path(resolve_checkpoint_dir()).expanduser()
    for name, path in [("data", data_path), ("checkpoints", checkpoint_path)]:
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            add(name, "OK", str(path))
        except OSError as exc:
            add(name, "ERROR", f"{path}: {exc}")

    try:
        usage = shutil.disk_usage(data_path)
        add("disk", "OK", f"{usage.free // (1024 * 1024)} MB free")
    except OSError as exc:
        add("disk", "WARN", str(exc))

    node_count = len([path for path in (ROOT / "nodes").glob("**/*.json") if path.name != "schema.json"])
    add("registry", "OK", f"{node_count} nodes; {len(ADAPTER_REGISTRY)} adapters")
    if warnings:
        lines.append(f"{warnings} warning(s)")
    return (1 if errors else 0), lines
