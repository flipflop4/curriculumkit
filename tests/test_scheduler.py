from __future__ import annotations


import pytest

from core.mix import MixNode
from core.scheduler import (
    InterleaveStage,
    SpiralStage,
    StageScheduler,
    interleave,
    spiral,
)
from core.exceptions import CurriculumConfigError


def _make_mix_node(mix_id: str = "mix.deadbeef") -> MixNode:
    spec = {
        "modality": "vision",
        "task": "classification",
        "evaluation": {"metric": "accuracy", "threshold": 0.9},
        "difficulty": 0.5,
    }
    return MixNode(
        source_ids=["a", "b"],
        source_specs=[spec, spec],
        mix_id=mix_id,
        input_schema={"shape": [1, 28, 28], "dtype": "float32", "range": [0, 1]},
        target_schema={"classes": 10},
        sampling_weights=[0.5, 0.5],
    )


def test_legacy_str_list_is_unchanged() -> None:
    assert list(StageScheduler(["a", "b", "c"])) == ["a", "b", "c"]


def test_legacy_mix_node_passthrough_is_unchanged() -> None:
    mix_node = _make_mix_node()
    assert list(StageScheduler(["a", mix_node, "b"])) == ["a", mix_node, "b"]


def test_interleave_factory_flattens_cycles() -> None:
    assert list(StageScheduler([interleave("a", "b", cycles=3)])) == [
        "a",
        "b",
        "a",
        "b",
        "a",
        "b",
    ]


def test_interleave_default_cycles_is_two() -> None:
    assert list(StageScheduler([interleave("a", "b")])) == ["a", "b", "a", "b"]


def test_spiral_factory_flattens_revisits() -> None:
    assert list(StageScheduler([spiral("a", "b", "c", period=1, revisits=1)])) == [
        "a",
        "b",
        "c",
        "a",
        "b",
        "c",
    ]


def test_spiral_with_zero_revisits_emits_once() -> None:
    assert list(StageScheduler([spiral("a", "b", revisits=0)])) == ["a", "b"]


def test_nested_spiral_of_interleave_flattens_correctly() -> None:
    # interleave("a","b") with cycles=2 -> [a,b,a,b]; then "c". Sequence is
    # [a,b,a,b,c]; one revisit appends the same sequence again.
    flat = list(StageScheduler([spiral(interleave("a", "b"), "c", revisits=1)]))
    assert flat == ["a", "b", "a", "b", "c", "a", "b", "a", "b", "c"]


def test_nested_interleave_of_spiral_flattens_correctly() -> None:
    # spiral("x","y", revisits=1) -> [x,y,x,y]; interleave that with "z" once.
    flat = list(
        StageScheduler([interleave(spiral("x", "y", revisits=1), "z", cycles=1)])
    )
    assert flat == ["x", "y", "x", "y", "z"]


def test_structural_stages_mixed_with_strings_and_mix_node() -> None:
    mix_node = _make_mix_node()
    flat = list(
        StageScheduler(
            [
                "pre",
                interleave("a", "b", cycles=2),
                mix_node,
                spiral("c", revisits=1),
            ]
        )
    )
    assert flat == ["pre", "a", "b", "a", "b", mix_node, "c", "c"]


def test_interleave_rejects_zero_cycles() -> None:
    with pytest.raises(CurriculumConfigError):
        interleave("a", "b", cycles=0)


def test_spiral_rejects_zero_period() -> None:
    with pytest.raises(CurriculumConfigError):
        spiral("a", "b", period=0)


def test_spiral_rejects_negative_revisits() -> None:
    with pytest.raises(CurriculumConfigError):
        spiral("a", "b", revisits=-1)


def test_interleave_requires_at_least_one_stage() -> None:
    with pytest.raises(CurriculumConfigError):
        InterleaveStage(stages=[], cycles=1)


def test_spiral_requires_at_least_one_stage() -> None:
    with pytest.raises(CurriculumConfigError):
        SpiralStage(stages=[], period=1, revisits=1)


def test_iter_returns_self_then_stops() -> None:
    scheduler = StageScheduler(["a", "b"])
    assert iter(scheduler) is scheduler
    assert next(scheduler) == "a"
    assert next(scheduler) == "b"
    with pytest.raises(StopIteration):
        next(scheduler)
