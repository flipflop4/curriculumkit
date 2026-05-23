from __future__ import annotations

from adapters.base import BaseAdapter, Sample


class CohortAdapter(BaseAdapter):
    """Wave 0 stub for cohort-execution nodes.

    A real cohort node will require a model factory and will create multiple
    model instances for multi-agent interaction. The engine rejects this
    execution type before construction until the Wave B+ cohort harness lands.
    """

    _MESSAGE = (
        "Cohort-execution nodes are not yet implemented. This is a Wave 0 "
        "stub. Cohort nodes must declare requires_model_factory: true and "
        "receive a model factory. See TASKS/36-environment-cohort-execution-types.md "
        "and PLANNING/developmental_curriculum_synthesis.md for the roadmap."
    )

    def get_dataset(self, split: str):
        raise NotImplementedError(self._MESSAGE)

    def get_dataloader(
        self, split: str, batch_size: int = 32, shuffle: bool = True
    ):
        raise NotImplementedError(self._MESSAGE)

    def get_sample(self, split: str, index: int) -> Sample:
        raise NotImplementedError(self._MESSAGE)
