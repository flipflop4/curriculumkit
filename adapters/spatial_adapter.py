"""Spatial Tier-B adapters built on the in-tree :mod:`adapters.gridworld`.

These adapters frame closed-loop sim tasks as dataset-style classification
problems: each ``_make_sample`` runs a short trajectory or builds a static
scene internally and emits a single ``(observation, target)`` pair. The
existing trainer and Evaluator stay unchanged.

Three nodes are implemented:

- ``spatial.frame_translation.v1`` - given an egocentric action sequence
  starting from a known pose, predict the final allocentric cell index.
- ``spatial.map_from_traversal.v1`` - given a sequence of egocentric
  views recorded along a path, predict the final allocentric cell index.
- ``spatial.occlusion_reasoning.v1`` - given a static scene with the
  agent, blockers, and a query cell, predict whether the query cell is
  visible from the agent.
"""

from __future__ import annotations

from typing import Any

import torch

from adapters.gridworld import (
    FACING_DELTAS,
    GridWorld,
    NUM_ACTIONS,
    line_of_sight_blocked,
)
from adapters.synthetic_adapter import _BaseSyntheticAdapter, _randint


# ---------------------------------------------------------------------------
# FrameTranslationAdapter
# ---------------------------------------------------------------------------


class FrameTranslationAdapter(_BaseSyntheticAdapter):
    """Egocentric -> allocentric translation.

    Observation layout (float tensor ``[2 + sequence_length, channels]``):

    - Row 0: one-hot of the agent's initial cell across ``grid_h * grid_w``
      slots in the first ``cells`` channels.
    - Row 1: one-hot of the agent's initial facing in the first 4 channels.
    - Rows ``2..2 + sequence_length - 1``: one-hot egocentric action tokens
      (forward / turn_left / turn_right / no-op) in the first ``NUM_ACTIONS``
      channels.

    ``channels = max(grid_h * grid_w, NUM_ACTIONS)`` so all rows share a
    consistent width and the unused slots are zero-padded.

    Target: integer in ``[0, grid_h * grid_w)`` - the agent's final
    allocentric cell index after executing the action sequence.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("grid_h", 5)
        cfg.setdefault("grid_w", 5)
        cfg.setdefault("sequence_length", 6)
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        L = int(cfg["sequence_length"])
        if H < 3 or W < 3:
            raise ValueError("generator.grid_h and grid_w must be >= 3")
        if L < 1:
            raise ValueError("generator.sequence_length must be >= 1")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        L = int(cfg["sequence_length"])
        cells = H * W
        channels = max(cells, NUM_ACTIONS)

        start_r = _randint(rng, 0, H)
        start_c = _randint(rng, 0, W)
        facing = _randint(rng, 0, 4)
        world = GridWorld(
            grid_h=H, grid_w=W, agent_r=start_r, agent_c=start_c, facing=facing
        )

        actions = [_randint(rng, 0, NUM_ACTIONS) for _ in range(L)]
        for a in actions:
            world.step(a)

        target = world.cell_index()

        obs = torch.zeros(2 + L, channels, dtype=torch.float32)
        obs[0, start_r * W + start_c] = 1.0
        obs[1, facing] = 1.0
        for i, a in enumerate(actions):
            obs[2 + i, a] = 1.0

        metadata = {
            "grid_h": H,
            "grid_w": W,
            "start_pos": [int(start_r), int(start_c)],
            "start_facing": int(facing),
            "actions": [int(a) for a in actions],
            "final_pos": [int(world.agent_r), int(world.agent_c)],
            "final_facing": int(world.facing),
            "target_cell": int(target),
        }
        return obs, int(target), metadata


# ---------------------------------------------------------------------------
# MapFromTraversalAdapter
# ---------------------------------------------------------------------------


class MapFromTraversalAdapter(_BaseSyntheticAdapter):
    """Predict the allocentric end-cell of a traversal from a sequence of
    egocentric views.

    The view at each step is a ``(2 * view_half + 1) x (2 * view_half + 1)``
    patch around the agent rotated into the agent's frame so "forward" is
    always up. Walls and out-of-bounds cells appear with distinct values in
    the patch.

    Observation layout (float tensor ``[sequence_length, view_size**2 * 3 + 4]``):

    - First ``view_size**2 * 3`` channels per step: one-hot of each cell's
      type (empty / wall / out-of-bounds), flattened.
    - Last 4 channels per step: one-hot of the agent's *facing* (action
      history of turns is encoded implicitly through facing).

    Target: integer in ``[0, grid_h * grid_w)`` - the allocentric cell
    index at the end of the traversal.

    The agent's initial position and facing are also exposed in row 0 of
    the observation through the view orientation; we additionally inject a
    fixed start-cell one-hot into ``metadata`` so the test suite can verify
    correctness, but the model itself reads only the view sequence.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("grid_h", 5)
        cfg.setdefault("grid_w", 5)
        cfg.setdefault("sequence_length", 6)
        cfg.setdefault("view_half", 1)
        cfg.setdefault("wall_density", 0.0)
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        L = int(cfg["sequence_length"])
        if H < 3 or W < 3:
            raise ValueError("generator.grid_h and grid_w must be >= 3")
        if L < 1:
            raise ValueError("generator.sequence_length must be >= 1")
        if int(cfg["view_half"]) < 1:
            raise ValueError("generator.view_half must be >= 1")
        wd = float(cfg["wall_density"])
        if not 0.0 <= wd < 0.5:
            raise ValueError("generator.wall_density must be in [0, 0.5)")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        L = int(cfg["sequence_length"])
        view_half = int(cfg["view_half"])
        wd = float(cfg["wall_density"])
        view_size = 2 * view_half + 1
        view_cells = view_size * view_size
        # Per cell: 3-way one-hot (empty/wall/oob). Plus 4-way facing one-hot.
        channels = view_cells * 3 + 4

        # Place walls (sparse). Keep the start cell wall-free.
        walls: set[tuple[int, int]] = set()
        if wd > 0:
            for r in range(H):
                for c in range(W):
                    u = float(_randint(rng, 0, 1 << 20)) / float(1 << 20)
                    if u < wd:
                        walls.add((r, c))
        # Always force the start cell to be empty.
        # Pick a wall-free start cell.
        free_cells = [(r, c) for r in range(H) for c in range(W) if (r, c) not in walls]
        if not free_cells:
            walls.clear()
            free_cells = [(r, c) for r in range(H) for c in range(W)]
        start_r, start_c = free_cells[_randint(rng, 0, len(free_cells))]
        facing = _randint(rng, 0, 4)
        world = GridWorld(
            grid_h=H,
            grid_w=W,
            agent_r=start_r,
            agent_c=start_c,
            facing=facing,
            walls=frozenset(walls),
        )

        obs = torch.zeros(L, channels, dtype=torch.float32)
        actions: list[int] = []
        for step_i in range(L):
            view = world.egocentric_view(half_size=view_half)
            # Encode each view cell as a 3-way one-hot.
            cell_idx = 0
            for vy in range(view_size):
                for vx in range(view_size):
                    v = view[vy][vx]
                    obs[step_i, cell_idx * 3 + int(v)] = 1.0
                    cell_idx += 1
            obs[step_i, view_cells * 3 + world.facing] = 1.0
            a = _randint(rng, 0, NUM_ACTIONS)
            actions.append(a)
            world.step(a)

        target = world.cell_index()
        metadata = {
            "grid_h": H,
            "grid_w": W,
            "view_half": view_half,
            "start_pos": [int(start_r), int(start_c)],
            "start_facing": int(facing),
            "actions": [int(a) for a in actions],
            "final_pos": [int(world.agent_r), int(world.agent_c)],
            "final_facing": int(world.facing),
            "target_cell": int(target),
            "num_walls": len(walls),
        }
        return obs, int(target), metadata


# ---------------------------------------------------------------------------
# OcclusionReasoningAdapter
# ---------------------------------------------------------------------------


class OcclusionReasoningAdapter(_BaseSyntheticAdapter):
    """Predict whether a query cell is occluded from the agent's view.

    Static scene: an agent at a known cell, ``num_blockers`` obstacle cells,
    and a query cell. The query is visible if the Bresenham line from agent
    to query passes through no blocker cell; occluded otherwise.

    Observation layout (float tensor ``[grid_h, grid_w, channels]`` where
    ``channels = 3``):

    - Channel 0: blocker mask.
    - Channel 1: agent cell.
    - Channel 2: query cell.

    Target: ``0`` (visible) or ``1`` (occluded). Labels are balanced by
    rejection-resampling on the query cell.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("grid_h", 8)
        cfg.setdefault("grid_w", 8)
        cfg.setdefault("num_blockers", 4)
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        if H < 4 or W < 4:
            raise ValueError("generator.grid_h and grid_w must be >= 4")
        if int(cfg["num_blockers"]) < 1:
            raise ValueError("generator.num_blockers must be >= 1")
        if int(cfg["num_blockers"]) > (H * W) // 2:
            raise ValueError(
                "generator.num_blockers too large; keep <= (H * W) / 2 so "
                "agent and query cells fit"
            )
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        num_blockers = int(cfg["num_blockers"])
        total_cells = H * W

        # Place agent.
        agent_idx = _randint(rng, 0, total_cells)
        ar, ac = agent_idx // W, agent_idx % W
        agent = (ar, ac)

        # Place blockers on distinct cells != agent.
        perm = torch.randperm(total_cells, generator=rng).tolist()
        blockers: set[tuple[int, int]] = set()
        for p in perm:
            r, c = int(p) // W, int(p) % W
            if (r, c) == agent:
                continue
            blockers.add((r, c))
            if len(blockers) >= num_blockers:
                break

        # Partition remaining cells by visibility status.
        visible_cells: list[tuple[int, int]] = []
        occluded_cells: list[tuple[int, int]] = []
        for r in range(H):
            for c in range(W):
                if (r, c) == agent or (r, c) in blockers:
                    continue
                if line_of_sight_blocked(agent, (r, c), blockers):
                    occluded_cells.append((r, c))
                else:
                    visible_cells.append((r, c))

        # Balance labels by picking the side first.
        target_label = _randint(rng, 0, 2)
        if target_label == 1 and not occluded_cells:
            target_label = 0
        elif target_label == 0 and not visible_cells:
            target_label = 1
        bucket = occluded_cells if target_label == 1 else visible_cells
        query = bucket[_randint(rng, 0, len(bucket))]

        obs = torch.zeros(H, W, 3, dtype=torch.float32)
        for br, bc in blockers:
            obs[br, bc, 0] = 1.0
        obs[ar, ac, 1] = 1.0
        obs[query[0], query[1], 2] = 1.0

        metadata = {
            "grid_h": H,
            "grid_w": W,
            "agent_pos": [int(ar), int(ac)],
            "query_pos": [int(query[0]), int(query[1])],
            "blockers": [[int(r), int(c)] for r, c in sorted(blockers)],
            "occluded": int(target_label),
            "num_visible_cells": len(visible_cells),
            "num_occluded_cells": len(occluded_cells),
        }
        return obs, int(target_label), metadata


__all__ = [
    "FrameTranslationAdapter",
    "MapFromTraversalAdapter",
    "OcclusionReasoningAdapter",
]


# ---------------------------------------------------------------------------
# Visibility helper for tests
# ---------------------------------------------------------------------------


def _expected_final_cell(
    grid_h: int,
    grid_w: int,
    start_r: int,
    start_c: int,
    facing: int,
    actions: list[int],
    walls: frozenset[tuple[int, int]] = frozenset(),
) -> int:
    """Public helper exposed for the tests: replay ``actions`` from the
    given start state and return the final flat cell index."""
    world = GridWorld(
        grid_h=grid_h,
        grid_w=grid_w,
        agent_r=start_r,
        agent_c=start_c,
        facing=facing,
        walls=walls,
    )
    # Keep imports happy even though FACING_DELTAS is used only inside step().
    _ = FACING_DELTAS
    for a in actions:
        world.step(a)
    return world.cell_index()
