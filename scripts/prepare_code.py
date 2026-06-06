"""Prepare code/ domain: stream CodeParrot Python raw UTF-8 bytes.

Usage:
    python scripts/prepare_code.py --out data/code --target-bytes 1_000_000_000

Requires: pip install curriculumkit[train]  (adds datasets>=2.0)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SHARD_BYTES = 100_000_000  # 100 MB per shard
TICK_BYTES = 10_000_000  # print progress every 10 MB
_CODE_DATASET = "codeparrot/codeparrot-clean"
_CODE_SPLIT = "train"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare CodeParrot Python code/ domain shards",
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

    ds = datasets.load_dataset(
        _CODE_DATASET,
        split=_CODE_SPLIT,
        streaming=True,
    )

    shard_idx = 0
    bytes_written = 0
    records_seen = 0
    last_tick = 0
    buf = bytearray()

    def _flush(shard: int, data: bytes) -> None:
        path = args.out / f"code_{shard:04d}.bin"
        path.write_bytes(data)
        print(f"  wrote {path.name}  ({len(data):,} bytes)", flush=True)

    for record in ds:
        records_seen += 1
        content: str = record.get("content", "")
        if not content:
            continue
        remaining = args.target_bytes - bytes_written
        if remaining <= 0:
            break
        raw = content.encode("utf-8", errors="replace")
        if len(raw) > remaining:
            raw = raw[:remaining]
        buf.extend(raw)
        bytes_written += len(raw)

        if bytes_written - last_tick >= TICK_BYTES:
            print(f"  {bytes_written / 1e6:.0f} MB / {args.target_bytes / 1e6:.0f} MB", flush=True)
            last_tick = bytes_written

        while len(buf) >= SHARD_BYTES:
            _flush(shard_idx, bytes(buf[:SHARD_BYTES]))
            buf = buf[SHARD_BYTES:]
            shard_idx += 1

        if bytes_written >= args.target_bytes:
            break

    if buf:
        _flush(shard_idx, bytes(buf))

    if bytes_written == 0:
        print(
            f"ERROR: streamed {records_seen:,} records from {_CODE_DATASET} but wrote 0 bytes. "
            "Check the dataset schema or network/authentication errors.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"\nDone. {shard_idx + (1 if buf else 0)} shards, {bytes_written:,} bytes total.")


if __name__ == "__main__":
    main()
