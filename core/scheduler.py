from __future__ import annotations


class StageScheduler:
    def __init__(self, stage_ids: list[str]):
        self.stage_ids = list(stage_ids)
        self._index = 0

    def __iter__(self):
        return self

    def __next__(self) -> str:
        if self._index >= len(self.stage_ids):
            raise StopIteration
        stage_id = self.stage_ids[self._index]
        self._index += 1
        return stage_id
