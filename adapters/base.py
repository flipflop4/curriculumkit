from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable, Optional

import torch
from torch.utils.data import Dataset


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


class HoldoutFilterDataset(Dataset):
    """Wrap a torch Dataset so samples whose label is in ``holdout_classes`` are skipped.

    Used by adapters to implement novelty/OOD evaluation: the train split is
    filtered to exclude the held-out classes, while the val split is left
    untouched so the primary metric reflects out-of-distribution behaviour.

    The wrapped dataset must yield ``(observation, target)`` tuples (the
    torchvision convention). ``target`` is coerced to int for the membership
    check, matching how :class:`TorchvisionAdapter` handles labels.
    """

    def __init__(self, dataset: Dataset, holdout_classes: Iterable[int]):
        self.dataset = dataset
        self.holdout_classes = set(int(label) for label in holdout_classes)
        # Pre-scan to build the surviving index list. Done once at construction;
        # iteration cost is O(N) but each sample still streams from the wrapped
        # dataset on access so this does not materialise observations.
        self._indices: list[int] = []
        for index in range(len(dataset)):
            label = _read_label(dataset, index)
            if label not in self.holdout_classes:
                self._indices.append(index)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index: int):
        return self.dataset[self._indices[index]]


def _read_label(dataset: Dataset, index: int) -> int:
    """Best-effort label read that avoids loading the observation when possible.

    Torchvision datasets expose ``targets`` (list/array) or ``labels``. Falling
    back to ``dataset[index]`` is safe but more expensive because it also
    transforms the observation; the fast path matters for CIFAR-scale data.
    """
    targets = getattr(dataset, "targets", None)
    if targets is not None:
        try:
            value = targets[index]
        except (TypeError, IndexError):
            value = None
        if value is not None:
            if isinstance(value, torch.Tensor):
                return int(value.item()) if value.ndim == 0 else int(value[0].item())
            return int(value)
    labels = getattr(dataset, "labels", None)
    if labels is not None:
        try:
            value = labels[index]
        except (TypeError, IndexError):
            value = None
        if value is not None:
            if isinstance(value, torch.Tensor):
                return int(value.item()) if value.ndim == 0 else int(value[0].item())
            return int(value)
    _, target = dataset[index]
    if isinstance(target, torch.Tensor):
        return int(target.item()) if target.ndim == 0 else int(target[0].item())
    return int(target)


def apply_holdout_filter(
    dataset: Dataset, node_spec: dict, split: str
) -> Dataset:
    """Apply ``holdout_classes`` filtering to a raw source dataset.

    Returns the input dataset unchanged unless ``node_spec["holdout_classes"]``
    is a non-empty list AND ``split == "train"``. The val/test splits are
    intentionally left untouched so OOD metrics see the held-out classes.
    """
    holdout = node_spec.get("holdout_classes") or []
    if not holdout or split != "train":
        return dataset
    return HoldoutFilterDataset(dataset, holdout)
