from __future__ import annotations


class CurriculumConfigError(Exception):
    pass


class CurriculumStageError(Exception):
    def __init__(self, stage_id: str, epoch: int, message: str):
        self.stage_id = stage_id
        self.epoch = epoch
        self.message = message
        super().__init__(f"Stage '{stage_id}' failed at epoch {epoch}: {message}")
