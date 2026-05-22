from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

from core.exceptions import CurriculumConfigError


@dataclass
class InterleaveStage:
    """A scheduling primitive that alternates through `stages` for `cycles` rounds.

    When flattened by `StageScheduler`, ``InterleaveStage([A, B, C], cycles=2)``
    emits ``[A, B, C, A, B, C]``. Stages may themselves be other structural
    primitives (`InterleaveStage`, `SpiralStage`) or leaf stages (`str` /
    `MixNode`). Flattening is fully recursive.
    """

    stages: list
    cycles: int = 2

    def __post_init__(self) -> None:
        if not self.stages:
            raise CurriculumConfigError("interleave() requires at least one stage.")
        if not isinstance(self.cycles, int) or self.cycles < 1:
            raise CurriculumConfigError("interleave(cycles=) must be a positive integer.")


@dataclass
class SpiralStage:
    """A scheduling primitive that revisits earlier stages after each `period`.

    ``SpiralStage([A, B, C], period=1, revisits=1)`` flattens to
    ``[A, B, C, A, B, C]``: the full sequence is emitted once, then revisited
    ``revisits`` more times. ``period`` controls how many stages elapse before
    a revisit slice begins (``period >= len(stages)`` collapses to the same
    behaviour as ``revisits + 1`` copies of the sequence).

    Stages may themselves be other structural primitives or leaf stages.
    """

    stages: list
    period: int = 1
    revisits: int = 1

    def __post_init__(self) -> None:
        if not self.stages:
            raise CurriculumConfigError("spiral() requires at least one stage.")
        if not isinstance(self.period, int) or self.period < 1:
            raise CurriculumConfigError("spiral(period=) must be a positive integer.")
        if not isinstance(self.revisits, int) or self.revisits < 0:
            raise CurriculumConfigError("spiral(revisits=) must be a non-negative integer.")


def interleave(*stages, cycles: int = 2) -> InterleaveStage:
    """Build an `InterleaveStage`.

    Usage:
        interleave("a", "b", cycles=3)  # -> [a, b, a, b, a, b]
    """
    return InterleaveStage(list(stages), cycles=cycles)


def spiral(*stages, period: int = 1, revisits: int = 1) -> SpiralStage:
    """Build a `SpiralStage`.

    Usage:
        spiral("a", "b", "c", revisits=1)  # -> [a, b, c, a, b, c]
    """
    return SpiralStage(list(stages), period=period, revisits=revisits)


def _flatten(stage) -> list:
    """Flatten a (possibly nested) stage into a linear list of leaf stages.

    Leaf stages are `str` (node ID, possibly version-pinned) and `MixNode`.
    Containers are `InterleaveStage` and `SpiralStage`. The function recurses
    into containers so any nesting depth works.
    """
    if isinstance(stage, InterleaveStage):
        # Flatten each child once; emit them concatenated, `cycles` times.
        child_sequence: list = []
        for child in stage.stages:
            child_sequence.extend(_flatten(child))
        out: list = []
        for _ in range(stage.cycles):
            out.extend(child_sequence)
        return out
    if isinstance(stage, SpiralStage):
        # Flatten each child once. Then emit the full flattened sequence,
        # followed by `revisits` further passes. `period` controls the
        # stride at which revisit windows begin within the original
        # sequence; with `period >= len(flat)` revisits just repeat the
        # whole sequence.
        flat: list = []
        for child in stage.stages:
            flat.extend(_flatten(child))
        out = list(flat)
        for revisit_index in range(stage.revisits):
            start = (revisit_index * stage.period) % len(flat) if stage.period < len(flat) else 0
            out.extend(flat[start:])
            if start > 0:
                out.extend(flat[:start])
        return out
    # Leaves: str, MixNode, or anything the engine treats as a stage_ref.
    return [stage]


class StageScheduler:
    """Flatten a heterogeneous list of stages into the linear sequence the engine consumes.

    Accepted items:
      * `str` node id (optionally `==`-pinned)
      * `MixNode` (from `core.mix.mix`)
      * `InterleaveStage` / `SpiralStage` (and arbitrary nesting of either)

    Iteration yields only the leaf items (`str` / `MixNode`), preserving the
    legacy contract used by `CurriculumEngine`.
    """

    def __init__(self, stages: Iterable):
        flattened: list = []
        for stage in stages:
            flattened.extend(_flatten(stage))
        self.stage_ids = flattened
        self._index = 0

    def __iter__(self) -> Iterator:
        return self

    def __next__(self):
        if self._index >= len(self.stage_ids):
            raise StopIteration
        stage_id = _resolve_stage(self.stage_ids[self._index])
        self._index += 1
        return stage_id


def _resolve_stage(stage):
    return stage
