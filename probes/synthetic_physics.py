"""Synthetic physics clip generator.

A minimal procedural physics dataset for Phase 1 verification of the VoE
probe. Each clip is a grayscale movie of a ball moving across the frame:

- "possible": the ball moves with constant velocity, optionally crossing
  behind an occluder.
- "impossible": at some midpoint, the ball teleports to a new location and
  continues from there.

Frame format: float32 in [0, 1], shape (T, 1, H, W).
"""

from __future__ import annotations

import torch


def _render(frame_size: int, x: float, y: float, radius: float = 1.5) -> torch.Tensor:
    grid_y = torch.arange(frame_size).float().unsqueeze(1)
    grid_x = torch.arange(frame_size).float().unsqueeze(0)
    dist = (grid_x - x) ** 2 + (grid_y - y) ** 2
    img = torch.clamp(1.0 - dist / (radius * radius), 0.0, 1.0)
    return img.unsqueeze(0)


def make_clip(
    *,
    impossible: bool,
    frame_size: int = 16,
    timesteps: int = 8,
    seed: int | None = None,
) -> torch.Tensor:
    """Return a single clip of shape (T, 1, H, W)."""

    if seed is not None:
        torch.manual_seed(seed)
    start_y = float(torch.randint(4, frame_size - 4, (1,)).item())
    velocity = float(torch.empty(1).uniform_(0.6, 1.4).item())
    frames = []
    x = 2.0
    for t in range(timesteps):
        if impossible and t == timesteps // 2:
            # Teleport.
            x = frame_size - 2.0 - x
        frames.append(_render(frame_size, x, start_y))
        x += velocity
    return torch.stack(frames, dim=0)


def make_dataset(
    *,
    n_possible: int = 10,
    n_impossible: int = 10,
    frame_size: int = 16,
    timesteps: int = 8,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (possible_clips, impossible_clips), each shape (N, T, 1, H, W)."""

    possible = torch.stack(
        [
            make_clip(impossible=False, frame_size=frame_size, timesteps=timesteps, seed=seed + i)
            for i in range(n_possible)
        ],
        dim=0,
    )
    impossible = torch.stack(
        [
            make_clip(
                impossible=True,
                frame_size=frame_size,
                timesteps=timesteps,
                seed=seed + 1000 + i,
            )
            for i in range(n_impossible)
        ],
        dim=0,
    )
    return possible, impossible
