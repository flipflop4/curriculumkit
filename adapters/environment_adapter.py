from __future__ import annotations

from adapters.base import BaseAdapter, Sample


class EnvironmentAdapter(BaseAdapter):
    """Wave 0 stub for environment-execution nodes.

    A real environment node will provide reset/step/close semantics instead of
    a dataloader. The engine rejects this execution type before construction
    until the Wave B+ environment harness lands.
    """

    _MESSAGE = (
        "Environment-execution nodes are not yet implemented. This is a Wave 0 "
        "stub. See docs/concepts/execution-types.md for the public "
        "execution-type contract."
    )

    def get_dataset(self, split: str):
        raise NotImplementedError(self._MESSAGE)

    def get_dataloader(
        self, split: str, batch_size: int = 32, shuffle: bool = True
    ):
        raise NotImplementedError(self._MESSAGE)

    def get_sample(self, split: str, index: int) -> Sample:
        raise NotImplementedError(self._MESSAGE)
