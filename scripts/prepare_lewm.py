"""Pre-train LeWM on visual data and save frozen weights.

If no real .bin files are found in --visual-data, synthetic clips are used
(sufficient for the VoE probe at Wave A scale).

Usage:
    python scripts/prepare_lewm.py \\
      --visual-data /path/to/vision/ \\
      --out /path/to/checkpoints/lewm_frozen.pt \\
      --steps 1000 \\
      --batch-size 16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.lewm import LeWM, LeWMConfig, train_lewm


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pre-train LeWM on visual data")
    p.add_argument("--visual-data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--frame-size", type=int, default=64, help="H=W of each frame (must match prepare_vision.py)")
    p.add_argument("--n-frames", type=int, default=8)
    return p.parse_args()


def _load_clips_from_dir(
    data_dir: Path,
    frame_size: int,
    n_frames: int,
) -> torch.Tensor | None:
    """Load up to the first 500 clips from raw .bin pixel files."""
    shards = sorted(data_dir.glob("*.bin"))[:10]
    if not shards:
        return None

    bytes_per_clip = frame_size * frame_size * n_frames
    clips: list[np.ndarray] = []

    for shard in shards:
        data = shard.read_bytes()
        n = len(data) // bytes_per_clip
        if n == 0:
            continue
        arr = np.frombuffer(data[: n * bytes_per_clip], dtype=np.uint8)
        arr = arr.reshape(n, n_frames, frame_size, frame_size)
        clips.append(arr)
        if sum(c.shape[0] for c in clips) >= 500:
            break

    if not clips:
        return None

    combined = np.concatenate(clips, axis=0)[:500]
    # (N, T, H, W) uint8 → (N, T, 1, H, W) float32
    tensor = torch.from_numpy(combined.astype(np.float32) / 255.0).unsqueeze(2)
    return tensor


def _synthetic_clips(frame_size: int, n_frames: int, n: int = 200) -> torch.Tensor:
    from probes.synthetic_physics import generate_clips

    clips_np = np.stack(
        [c for c in generate_clips(n, n_frames=n_frames, height=frame_size, width=frame_size)]
    )
    return torch.from_numpy(clips_np.astype(np.float32) / 255.0).unsqueeze(2)


def main() -> None:
    args = _parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    clips = _load_clips_from_dir(args.visual_data, args.frame_size, args.n_frames)
    if clips is None:
        print("[lewm] no .bin files found — using synthetic clips", flush=True)
        clips = _synthetic_clips(args.frame_size, args.n_frames)
    else:
        print(f"[lewm] loaded {clips.shape[0]} clips from {args.visual_data}", flush=True)

    print(f"[lewm] clips shape: {tuple(clips.shape)}", flush=True)

    cfg = LeWMConfig(frame_size=args.frame_size)
    lewm = LeWM(cfg)

    print(f"[lewm] training for {args.steps} steps, batch_size={args.batch_size}", flush=True)
    history = train_lewm(lewm, clips, steps=args.steps, lr=1e-3, batch_size=args.batch_size)

    if history:
        print(f"[lewm] loss: {history[0]:.4f} → {history[-1]:.4f}", flush=True)

    lewm.freeze()
    torch.save(lewm.state_dict(), args.out)
    print(f"[lewm] saved frozen weights: {args.out}", flush=True)


if __name__ == "__main__":
    main()
