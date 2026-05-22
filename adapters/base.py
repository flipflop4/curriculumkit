from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class Sample:
    observation: torch.Tensor
    target: int | torch.Tensor
    metadata: dict
    reward: float = 0.0
    done: bool = False
    next_observation: Optional[torch.Tensor] = None

    def as_dict(self) -> dict:
        return {
            "observation": self.observation,
            "target": self.target,
            "metadata": self.metadata,
            "reward": self.reward,
            "done": self.done,
            "next_observation": self.next_observation,
        }


class BaseAdapter(ABC):
    def __init__(
        self,
        node_spec: dict,
        data_root: str = "~/.curriculum/data",
        cache_data_root: str | None = None,
    ):
        self.node_spec = node_spec
        self.data_root = data_root
        self.cache_data_root = cache_data_root

    @property
    def _effective_root(self) -> str:
        """The directory the adapter should read/download into.

        When ``cache_data_root`` is set, this returns the cache root so that
        downloaded datasets land in a persistent location. Otherwise it
        returns the working ``data_root``.
        """
        return self.cache_data_root if self.cache_data_root else self.data_root

    @abstractmethod
    def get_dataset(self, split: str) -> torch.utils.data.Dataset:
        """Return a Dataset for the given split: 'train', 'val', or 'test'."""
        ...

    @abstractmethod
    def get_dataloader(
        self, split: str, batch_size: int = 32, shuffle: bool = True
    ) -> torch.utils.data.DataLoader:
        ...

    @abstractmethod
    def get_sample(self, split: str, index: int) -> Sample:
        ...

    def cleanup(self) -> None:
        """Delete any on-disk dataset files written under ``data_root``.

        Default implementation is a no-op. Adapters that download datasets
        should override this to remove their on-disk footprint when the
        engine is run with ``cleanup_datasets`` other than ``"never"``.

        Cleanup MUST only touch ``data_root``; ``cache_data_root`` is a
        persistent cache and is never deleted by this method.
        """
        return None
