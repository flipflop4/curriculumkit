"""Prepare code/ domain: stream The Stack v2 Python (first shard) raw UTF-8 bytes.

Usage:
    python scripts/prepare_code.py --out data/code --target-bytes 1_000_000_000

Authentication: The Stack v2 requires a Hugging Face account and dataset access.
Set the HF_TOKEN environment variable before running:
    export HF_TOKEN=hf_...
    python scripts/prepare_code.py --out data/code

Requires: pip install curriculumkit[train]  (adds datasets>=2.0)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SHARD_BYTES = 100_000_000  # 100 MB per shard
_STACK_DATASET = "bigcode/the-stack-v2"
_STACK_SPLIT = "train"
_STACK_DATA_FILES = "data/train-00000-*"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare The Stack v2 Python code/ domain shards",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Authentication:\n"
            "  The Stack v2 requires a HuggingFace account with dataset access.\n"
            "  Set HF_TOKEN environment variable: export HF_TOKEN=hf_...\n"
        ),
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target-bytes", type=int, default=1_000_000_000)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    try:
        import datasets  # type: ignore[import-not-found]
    except ImportError:
        print("ERROR: 'datasets' not installed. Run: pip install curriculumkit[train]", file=sys.stderr)
        sys.exit(1)

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print(
            "WARNING: HF_TOKEN not set. The Stack v2 may require authentication.\n"
            "Set: export HF_TOKEN=hf_...",
            file=sys.stderr,
        )

    ds = datasets.load_dataset(
        _STACK_DATASET,
        split=_STACK_SPLIT,
        streaming=True,
        data_files=_STACK_DATA_FILES,
        token=hf_token or None,
    )

    shard_idx = 0
    bytes_written = 0
    buf = bytearray()

    def _flush(shard: int, data: bytes) -> None:
        path = args.out / f"code_{shard:04d}.bin"
        path.write_bytes(data)
        print(f"  wrote {path.name}  ({len(data):,} bytes)", flush=True)

    for record in ds:
        lang = record.get("lang", "")
        if lang and lang.lower() != "python":
            continue
        content: str = record.get("content", "")
        if not content:
            continue
        raw = content.encode("utf-8", errors="replace")
        buf.extend(raw)
        bytes_written += len(raw)

        if len(buf) >= SHARD_BYTES:
            _flush(shard_idx, bytes(buf[:SHARD_BYTES]))
            buf = buf[SHARD_BYTES:]
            shard_idx += 1
            print(f"progress: {bytes_written:,} / {args.target_bytes:,} bytes", flush=True)

        if bytes_written >= args.target_bytes:
            break

    if buf:
        _flush(shard_idx, bytes(buf))

    print(f"\nDone. {shard_idx + (1 if buf else 0)} shards, {bytes_written:,} bytes total.")


if __name__ == "__main__":
    main()
