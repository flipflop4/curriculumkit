from __future__ import annotations


class CurriculumError(Exception):
    pass


class CurriculumConfigError(CurriculumError):
    pass


class NodeExecutionTypeNotImplementedError(CurriculumConfigError):
    pass


class CurriculumStageError(CurriculumError):
    def __init__(self, stage_id: str, epoch: int, message: str):
        self.stage_id = stage_id
        self.epoch = epoch
        self.message = message
        super().__init__(f"Stage '{stage_id}' failed at epoch {epoch}: {message}")


class CallbackError(CurriculumError):
    pass
