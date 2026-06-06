"""Prepare lang/ domain: stream FineWeb-Edu (score >= 4) raw UTF-8 bytes.

Usage:
    python scripts/prepare_lang.py --out data/lang --target-bytes 3_000_000_000

Requires: pip install curriculumkit[train]  (adds datasets>=2.0)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SHARD_BYTES = 100_000_000  # 100 MB per shard


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare FineWeb-Edu lang/ domain shards")
    p.add_argument("--out", type=Path, required=True, help="Output directory for shard files")
    p.add_argument(
        "--target-bytes",
        type=int,
        default=3_000_000_000,
        help="Stop after writing this many raw UTF-8 bytes (default: 3 GB)",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    try:
        import datasets  # type: ignore[import-not-found]
    except ImportError:
        print("ERROR: 'datasets' not installed. Run: pip install curriculumkit[train]", file=sys.stderr)
        sys.exit(1)

    ds = datasets.load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="default",
        split="train",
        streaming=True,
    )

    TICK_BYTES = 10_000_000  # print a dot every 10 MB

    shard_idx = 0
    bytes_written = 0
    last_tick = 0
    buf: list[bytes] = []
    buf_size = 0

    def _flush(shard: int, data: bytes) -> None:
        path = args.out / f"lang_{shard:04d}.bin"
        path.write_bytes(data)
        print(f"  wrote {path.name}  ({len(data):,} bytes)", flush=True)

    for record in ds:
        score = record.get("score", 0)
        if score < 4:
            continue
        text: str = record.get("text", "")
        if not text:
            continue
        raw = text.encode("utf-8", errors="replace")
        buf.append(raw)
        buf_size += len(raw)
        bytes_written += len(raw)

        if bytes_written - last_tick >= TICK_BYTES:
            print(f"  {bytes_written / 1e6:.0f} MB / {args.target_bytes / 1e6:.0f} MB", flush=True)
            last_tick = bytes_written

        if buf_size >= SHARD_BYTES:
            _flush(shard_idx, b"".join(buf))
            shard_idx += 1
            buf = []
            buf_size = 0

        if bytes_written >= args.target_bytes:
            break

    if buf:
        _flush(shard_idx, b"".join(buf))

    print(f"\nDone. {shard_idx + (1 if buf else 0)} shards, {bytes_written:,} bytes total.")


if __name__ == "__main__":
    main()
