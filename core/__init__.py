from core.engine import CurriculumEngine
from core.evaluation import register_metric
from core.exceptions import CallbackError, CurriculumConfigError, CurriculumStageError
from core.mix import mix
from core.stage import StageResult

_engine = CurriculumEngine()


def run(stages, model, **kwargs) -> list[StageResult]:
    return _engine.run(stages, model, **kwargs)


__all__ = [
    "CallbackError",
    "CurriculumConfigError",
    "CurriculumEngine",
    "CurriculumStageError",
    "StageResult",
    "mix",
    "register_metric",
    "run",
]
