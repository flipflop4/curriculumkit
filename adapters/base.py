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
    def __init__(self, node_spec: dict, data_root: str = "~/.curriculum/data"):
        self.node_spec = node_spec
        self.data_root = data_root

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
