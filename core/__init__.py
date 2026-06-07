from core.consolidation import (
    evaluate_routing_entropy,
    freeze_module,
    prune_unused,
    replay_memory,
    sleep_phase,
)
from core.engine import CurriculumEngine, list_runs
from core.evaluation import register_metric
from core.exceptions import (
    CallbackError,
    CurriculumConfigError,
    CurriculumStageError,
    NodeExecutionTypeNotImplementedError,
)
from core.introspection import (
    MissingCapabilityError,
    SupportsConfidence,
    SupportsExpertTrace,
    SupportsMemoryRead,
    SupportsMemoryWrite,
    SupportsRoutingTrace,
    SupportsSurprise,
    capabilities,
)
from core.mix import mix
from core.scheduler import InterleaveStage, SpiralStage, interleave, spiral
from core.stage import StageResult
from core.stage_binding import StageBinding, SupportsStageBinding
from core.training_state import StateVersionError, TrainingState

_engine = CurriculumEngine()


def run(stages, model, **kwargs) -> list[StageResult]:
    return _engine.run(stages, model, **kwargs)


__all__ = [
    "CallbackError",
    "CurriculumConfigError",
    "CurriculumEngine",
    "CurriculumStageError",
    "InterleaveStage",
    "MissingCapabilityError",
    "NodeExecutionTypeNotImplementedError",
    "SpiralStage",
    "StageResult",
    "StageBinding",
    "StateVersionError",
    "SupportsConfidence",
    "SupportsExpertTrace",
    "SupportsMemoryRead",
    "SupportsMemoryWrite",
    "SupportsRoutingTrace",
    "SupportsSurprise",
    "SupportsStageBinding",
    "TrainingState",
    "capabilities",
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
