from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


DEFAULT_DATA_ROOT = "~/.curriculum/data"
DEFAULT_CHECKPOINT_DIR = "~/.curriculum/checkpoints"
CONFIG_PATH = "~/.curriculum/config.json"
VALID_KEYS = {
    "data_root",
    "cache_data_root",
    "checkpoint_dir",
}


def load_config() -> dict[str, Any]:
    path = config_path()
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        return {}
    return {key: value for key, value in config.items() if key in VALID_KEYS}


def save_config(config: dict[str, Any]) -> Path:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = {
        key: value
        for key, value in config.items()
        if key in VALID_KEYS and value not in (None, "")
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(cleaned, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


def set_config_value(key: str, value: str) -> Path:
    if key not in VALID_KEYS:
        raise ValueError(f"Unknown config key: {key}")
    config = load_config()
    config[key] = value
    return save_config(config)


def get_config_value(key: str) -> Any:
    if key not in VALID_KEYS:
        raise ValueError(f"Unknown config key: {key}")
    return _env_value(key) or load_config().get(key)


def resolve_data_root(data_root: str | os.PathLike | None = None) -> str:
    if data_root is not None:
        return str(data_root)
    return str(get_config_value("data_root") or DEFAULT_DATA_ROOT)


def resolve_cache_data_root(cache_data_root: str | os.PathLike | None = None) -> str | None:
    if cache_data_root is not None:
        return str(cache_data_root)
    value = get_config_value("cache_data_root")
    return str(value) if value else None


def resolve_checkpoint_dir(checkpoint_dir: str | os.PathLike | None = None) -> str:
    if checkpoint_dir is not None:
        return str(checkpoint_dir)
    return str(get_config_value("checkpoint_dir") or DEFAULT_CHECKPOINT_DIR)


def config_report() -> tuple[int, list[str]]:
    config = load_config()
    lines = [f"Config file: {config_path()}"]
    for key in sorted(VALID_KEYS):
        value = _env_value(key) or config.get(key) or _default_for(key) or ""
        source = "env" if _env_value(key) else "file" if key in config else "default"
        lines.append(f"{key}: {value} ({source})")
    return 0, lines


def _env_value(key: str) -> str | None:
    return os.environ.get(f"CURRICULUMKIT_{key.upper()}")


def config_path() -> Path:
    return Path(CONFIG_PATH).expanduser()


def _default_for(key: str) -> str | None:
    if key == "data_root":
        return DEFAULT_DATA_ROOT
    if key == "checkpoint_dir":
        return DEFAULT_CHECKPOINT_DIR
    return None
