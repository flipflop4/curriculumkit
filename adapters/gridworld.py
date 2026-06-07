"""Small in-tree grid environment used by the spatial Tier-B adapters.

This is deliberately not a closed-loop training environment: each adapter
that uses it runs a short trajectory internally to produce (observation,
target) pairs for the existing dataset-style trainer. The helper centralises
the grid bookkeeping (positions, facing, action semantics, egocentric
views, line-of-sight) so the three adapters stay focused on their task
framing.

The action space matches the Tier-A perspective-taking facing convention:

  0 = forward (one cell in the current facing direction)
  1 = turn left  (facing decremented mod 4)
  2 = turn right (facing incremented mod 4)
  3 = no-op (stays in place, same facing)

Facing: 0 = north (-r), 1 = east (+c), 2 = south (+r), 3 = west (-c).
"""

from __future__ import annotations

from dataclasses import dataclass


FACING_DELTAS: tuple[tuple[int, int], ...] = (
    (-1, 0),  # 0: north
    (0, 1),   # 1: east
    (1, 0),   # 2: south
    (0, -1),  # 3: west
)


ACTION_FORWARD = 0
ACTION_TURN_LEFT = 1
ACTION_TURN_RIGHT = 2
ACTION_NOOP = 3
NUM_ACTIONS = 4


@dataclass
class GridWorld:
    """Mutable agent-on-grid bookkeeping.

    No reward, no episode end - downstream adapters drive the sim with
    fixed-length trajectories and read off the state they need.
    """

    grid_h: int
    grid_w: int
    agent_r: int
    agent_c: int
    facing: int
    walls: frozenset[tuple[int, int]] = frozenset()

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.grid_h and 0 <= c < self.grid_w

    def is_passable(self, r: int, c: int) -> bool:
        return self.in_bounds(r, c) and (r, c) not in self.walls

    def step(self, action: int) -> None:
        if action == ACTION_FORWARD:
            dr, dc = FACING_DELTAS[self.facing]
            nr, nc = self.agent_r + dr, self.agent_c + dc
            if self.is_passable(nr, nc):
                self.agent_r = nr
                self.agent_c = nc
        elif action == ACTION_TURN_LEFT:
            self.facing = (self.facing - 1) % 4
        elif action == ACTION_TURN_RIGHT:
            self.facing = (self.facing + 1) % 4
        elif action == ACTION_NOOP:
            pass
        else:
            raise ValueError(f"unknown action {action!r}")

    def position(self) -> tuple[int, int]:
        return self.agent_r, self.agent_c

    def cell_index(self, r: int | None = None, c: int | None = None) -> int:
        """Flat cell index in row-major order."""
        if r is None:
            r = self.agent_r
        if c is None:
            c = self.agent_c
        return r * self.grid_w + c

    def egocentric_view(self, half_size: int = 1) -> list[list[int]]:
        """Return a (2*half_size + 1) x (2*half_size + 1) patch around the
        agent, *rotated into the agent's frame* so "forward" is always up.

        Cell values: 0 = empty, 1 = wall, 2 = out-of-bounds.
        The agent's own cell is always the centre and reads 0.
        """
        size = 2 * half_size + 1
        view = [[0 for _ in range(size)] for _ in range(size)]
        # For each cell in the rotated view, figure out the corresponding
        # world cell. (dy, dx) in the rotated frame -> world delta depends on
        # facing.
        for dy in range(-half_size, half_size + 1):
            for dx in range(-half_size, half_size + 1):
                # In the agent frame: dy is forward (negative = behind),
                # dx is rightward (positive = right of facing).
                if self.facing == 0:    # north
                    world_dr, world_dc = dy, dx
                elif self.facing == 1:  # east
                    world_dr, world_dc = dx, -dy
                elif self.facing == 2:  # south
                    world_dr, world_dc = -dy, -dx
                else:                    # west
                    world_dr, world_dc = -dx, dy
                wr = self.agent_r + world_dr
                wc = self.agent_c + world_dc
                vy = dy + half_size
                vx = dx + half_size
                if not self.in_bounds(wr, wc):
                    view[vy][vx] = 2
                elif (wr, wc) in self.walls:
                    view[vy][vx] = 1
                else:
                    view[vy][vx] = 0
        return view


def line_of_sight_blocked(
    src: tuple[int, int],
    dst: tuple[int, int],
    blockers: set[tuple[int, int]] | frozenset[tuple[int, int]],
) -> bool:
    """Bresenham line from ``src`` to ``dst`` (exclusive of both endpoints):
    return True if any cell on the line is in ``blockers``.

    Used by ``OcclusionReasoningAdapter`` to decide whether a query cell is
    occluded from the agent's viewpoint.
    """
    r0, c0 = src
    r1, c1 = dst
    if src == dst:
        return False
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc
    r, c = r0, c0
    while True:
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc
        if (r, c) == (r1, c1):
            return False
        if (r, c) in blockers:
            return True


__all__ = [
    "ACTION_FORWARD",
    "ACTION_TURN_LEFT",
    "ACTION_TURN_RIGHT",
    "ACTION_NOOP",
    "NUM_ACTIONS",
    "FACING_DELTAS",
    "GridWorld",
    "line_of_sight_blocked",
]
