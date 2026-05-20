from core.engine import CurriculumEngine
from core.mix import mix
from core.stage import StageResult

_engine = CurriculumEngine()


def run(stages, model, **kwargs) -> list[StageResult]:
    return _engine.run(stages, model, **kwargs)


__all__ = ["CurriculumEngine", "StageResult", "mix", "run"]
