"""Prepare vision/ domain: synthetic child-perspective frames as raw 8-bit pixel bytes.

Each clip is serialised as a flat sequence of raw uint8 pixel bytes
(H*W bytes per frame, T frames per clip, no headers). Written in 100 MB shards.

Usage:
    python scripts/prepare_vision.py --out data/vision --target-bytes 500_000_000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from probes.synthetic_physics import generate_clips

SHARD_BYTES = 100_000_000  # 100 MB per shard
_N_FRAMES = 8
_FRAME_SIZE = 64  # 64×64 grayscale


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare synthetic vision/ domain shards")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target-bytes", type=int, default=500_000_000)
    p.add_argument("--frame-size", type=int, default=_FRAME_SIZE)
    p.add_argument("--n-frames", type=int, default=_N_FRAMES)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    bytes_per_clip = args.frame_size * args.frame_size * args.n_frames
    n_clips_needed = (args.target_bytes + bytes_per_clip - 1) // bytes_per_clip

    shard_idx = 0
    bytes_written = 0
    buf = bytearray()

    def _flush(shard: int, data: bytes) -> None:
        path = args.out / f"vision_{shard:04d}.bin"
        path.write_bytes(data)
        print(f"  wrote {path.name}  ({len(data):,} bytes)", flush=True)

    for clip in generate_clips(n_clips_needed, n_frames=args.n_frames, height=args.frame_size, width=args.frame_size):
        # clip: (T, H, W) uint8
        buf.extend(clip.tobytes())
        bytes_written += clip.nbytes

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
