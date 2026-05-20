from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from adapters.registry import get_adapter


def check_adapter(path: str | Path, samples: int = 5) -> tuple[int, list[str]]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        node = json.load(handle)

    lines = [f"Checking adapter for {node['id']}..."]
    try:
        adapter = get_adapter(node)
        expected_shape = tuple(node["input_schema"]["shape"])
        expected_min, expected_max = node["input_schema"]["range"]
        for index in range(samples):
            sample = adapter.get_sample("train", index)
            observation = sample.observation
            if tuple(observation.shape) != expected_shape:
                raise ValueError(
                    f"Sample shape {tuple(observation.shape)} does not match {expected_shape}"
                )
            if observation.dtype != torch.float32:
                raise ValueError(f"dtype {observation.dtype} is not torch.float32")
            if float(observation.min()) < expected_min or float(observation.max()) > expected_max:
                raise ValueError(
                    f"value range [{float(observation.min())}, {float(observation.max())}] "
                    f"is outside [{expected_min}, {expected_max}]"
                )
            if sample.metadata.get("node_id") != node["id"]:
                raise ValueError("metadata.node_id does not match node id")
    except Exception as exc:
        lines.append(f"  ✗ {exc}")
        return 1, lines

    lines.extend(
        [
            f"  ✓ Sample shape matches input_schema: {expected_shape}",
            "  ✓ dtype: float32",
            f"  ✓ value range: [{float(expected_min)}, {float(expected_max)}]",
            f"  ✓ metadata.node_id: {node['id']}",
            f"  {samples}/{samples} samples valid",
        ]
    )
    return 0, lines


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args(argv)

    code, lines = check_adapter(args.path, samples=args.samples)
    stream = sys.stderr if code else sys.stdout
    print("\n".join(lines), file=stream)
    return code
