from core.consolidation import (
    evaluate_routing_entropy,
    freeze_module,
    prune_unused,
    replay_memory,
    sleep_phase,
)
from core.engine import CurriculumEngine, list_runs
from core.evaluation import register_metric
from core.exceptions import CallbackError, CurriculumConfigError, CurriculumStageError
from core.mix import mix
from core.scheduler import InterleaveStage, SpiralStage, interleave, spiral
from core.stage import StageResult

_engine = CurriculumEngine()


def run(stages, model, **kwargs) -> list[StageResult]:
    return _engine.run(stages, model, **kwargs)


__all__ = [
    "CallbackError",
    "CurriculumConfigError",
    "CurriculumEngine",
    "CurriculumStageError",
    "InterleaveStage",
    "SpiralStage",
    "StageResult",
    "evaluate_routing_entropy",
    "freeze_module",
    "interleave",
    "list_runs",
    "mix",
    "prune_unused",
    "register_metric",
    "replay_memory",
    "run",
    "sleep_phase",
    "spiral",
]
