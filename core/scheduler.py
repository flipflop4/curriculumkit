from __future__ import annotations


class StageScheduler:
    def __init__(self, stage_ids: list):
        self.stage_ids = list(stage_ids)
        self._index = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self._index >= len(self.stage_ids):
            raise StopIteration
        stage_id = _resolve_stage(self.stage_ids[self._index])
        self._index += 1
        return stage_id


def _resolve_stage(stage):
    from core.mix import MixNode

    if isinstance(stage, MixNode):
        return stage
    return stage
