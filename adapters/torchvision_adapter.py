from __future__ import annotations

import shutil
import warnings
from pathlib import Path
from typing import Any

import torch
from torch.utils.data._utils.collate import default_collate
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets

from adapters.base import BaseAdapter, Sample, apply_holdout_filter
from adapters.transforms import resolve_transforms


DATASET_REGISTRY = {
    "torchvision.mnist": datasets.MNIST,
    "torchvision.fashionmnist": datasets.FashionMNIST,
    "torchvision.cifar10": datasets.CIFAR10,
    "torchvision.kmnist": datasets.KMNIST,
    "torchvision.qmnist": datasets.QMNIST,
    "torchvision.usps": datasets.USPS,
    "torchvision.emnist_letters": datasets.EMNIST,
    "torchvision.semeion": datasets.SEMEION,
    "torchvision.svhn": datasets.SVHN,
    "torchvision.cifar100": datasets.CIFAR100,
    "torchvision.stl10": datasets.STL10,
    "torchvision.omniglot": datasets.Omniglot,
    "torchvision.gtsrb": datasets.GTSRB,
    "torchvision.flowers102": datasets.Flowers102,
    "torchvision.food101": datasets.Food101,
    "torchvision.dtd": datasets.DTD,
    "torchvision.eurosat": datasets.EuroSAT,
    "torchvision.oxford_iiit_pet": datasets.OxfordIIITPet,
    "torchvision.imagenette": datasets.Imagenette,
}


# Subdirectory each torchvision dataset writes under its ``root``. Used by
# ``TorchvisionAdapter.cleanup`` to delete only the dataset this adapter
# manages rather than the entire data root. ``None`` means files land
# directly under ``root`` (so cleanup is conservative and skipped).
DATASET_SUBDIR = {
    "torchvision.mnist": "MNIST",
    "torchvision.fashionmnist": "FashionMNIST",
    "torchvision.cifar10": "cifar-10-batches-py",
    "torchvision.kmnist": "KMNIST",
    "torchvision.qmnist": "QMNIST",
    "torchvision.usps": "USPS",
    "torchvision.emnist_letters": "EMNIST",
    "torchvision.semeion": "SEMEION",
    "torchvision.svhn": "SVHN",
    "torchvision.cifar100": "cifar-100-python",
    "torchvision.stl10": "stl10_binary",
    "torchvision.omniglot": "omniglot-py",
    "torchvision.gtsrb": "gtsrb",
    "torchvision.flowers102": "flowers-102",
    "torchvision.food101": "food-101",
    "torchvision.dtd": "dtd",
    "torchvision.eurosat": "eurosat",
    "torchvision.oxford_iiit_pet": "oxford-iiit-pet",
    "torchvision.imagenette": "imagenette2-160",
}


class _SampleDataset(Dataset):
    def __init__(self, adapter: "TorchvisionAdapter", split: str):
        self.adapter = adapter
        self.split = split
        self.dataset = adapter._get_wrapped_dataset(split)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict:
        return self.adapter._make_sample(self.dataset[index], self.split, index).as_dict()


class TorchvisionAdapter(BaseAdapter):
    def __init__(
        self,
        node_spec: dict,
        data_root: str = "~/.curriculum/data",
        cache_data_root: str | None = None,
        seed: int | None = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        prefetch_factor: int | None = None,
    ):
        super().__init__(node_spec, data_root, cache_data_root=cache_data_root)
        self._transform = resolve_transforms(node_spec.get("transforms", []))
        self._split_cache: dict[str, Dataset] = {}
        self.seed = 42 if seed is None else seed
        self._dataloader_kwargs = {
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "persistent_workers": persistent_workers if num_workers > 0 else False,
        }
        if prefetch_factor is not None and num_workers > 0:
            self._dataloader_kwargs["prefetch_factor"] = prefetch_factor

    def get_dataset(self, split: str) -> Dataset:
        self._validate_split(split)
        return _SampleDataset(self, split)

    def get_dataloader(
        self, split: str, batch_size: int = 32, shuffle: bool = True
    ) -> DataLoader:
        if split != "train":
            shuffle = False
        return DataLoader(
            self.get_dataset(split),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=_collate_samples,
            **self._dataloader_kwargs,
        )

    def get_sample(self, split: str, index: int) -> Sample:
        self._validate_split(split)
        dataset = self._get_wrapped_dataset(split)
        return self._make_sample(dataset[index], split, index)

    def _get_wrapped_dataset(self, split: str) -> Dataset:
        if split in self._split_cache:
            return self._split_cache[split]

        if split in {"train", "val"}:
            source = self._build_source_dataset(train=True)
            train_ratio = float(self.node_spec.get("train_ratio", 0.8))
            if not 0 < train_ratio < 1:
                raise ValueError("train_ratio must be between 0 and 1")
            train_size = int(len(source) * train_ratio)
            val_size = len(source) - train_size
            generator = torch.Generator().manual_seed(self.seed)
            train_dataset, val_dataset = random_split(
                source, [train_size, val_size], generator=generator
            )
            # holdout_classes is filtered only on the train split so val
            # remains in-distribution-plus-OOD; the configured metric then
            # measures novelty/OOD generalisation.
            train_dataset = apply_holdout_filter(train_dataset, self.node_spec, "train")
            self._split_cache["train"] = train_dataset
            self._split_cache["val"] = val_dataset
        elif split == "test":
            self._split_cache["test"] = self._build_source_dataset(train=False)
        else:
            self._validate_split(split)

        return self._split_cache[split]

    def _build_source_dataset(self, train: bool) -> Dataset:
        """Construct the underlying torchvision dataset for train/test.

        Branches on ``dataset_adapter`` because torchvision does not use a
        uniform constructor signature:

        - MNIST family (MNIST/FashionMNIST/KMNIST/QMNIST/USPS/CIFAR10/
          CIFAR100/EMNIST): ``train=True/False`` boolean.
        - SVHN, STL10, GTSRB: ``split="train"|"test"`` (and friends).
        - EMNIST: also takes ``split=`` for the letters/digits/etc. subset.
        - Omniglot: ``background=True`` is the training set; ``False`` is
          the evaluation set.
        - SEMEION: single, undivided set; ``random_split`` derives train and
          val and the same source is reused for test.
        - EuroSAT: single, undivided set; ``random_split`` derives train and
          val and the same source is reused for test.
        """
        key = self.node_spec["dataset_adapter"]
        dataset_cls = DATASET_REGISTRY.get(key)
        if dataset_cls is None:
            raise ValueError(f"No torchvision dataset registered for '{key}'")
        root = str(Path(self._effective_root).expanduser())
        common = {"root": root, "download": True, "transform": self._transform}

        if key == "torchvision.svhn":
            return dataset_cls(split="train" if train else "test", **common)
        if key == "torchvision.emnist_letters":
            return dataset_cls(split="letters", train=train, **common)
        if key == "torchvision.stl10":
            return dataset_cls(split="train" if train else "test", **common)
        if key == "torchvision.omniglot":
            return dataset_cls(background=train, **common)
        if key == "torchvision.gtsrb":
            return dataset_cls(split="train" if train else "test", **common)
        if key == "torchvision.semeion":
            return dataset_cls(**common)
        if key == "torchvision.flowers102":
            return dataset_cls(split="train" if train else "test", **common)
        if key == "torchvision.food101":
            return dataset_cls(split="train" if train else "test", **common)
        if key == "torchvision.dtd":
            return dataset_cls(split="train" if train else "test", **common)
        if key == "torchvision.eurosat":
            return dataset_cls(**common)
        if key == "torchvision.oxford_iiit_pet":
            return dataset_cls(
                split="trainval" if train else "test",
                target_types="category",
                **common,
            )
        if key == "torchvision.imagenette":
            return dataset_cls(split="train" if train else "val", size="160px", **common)
        return dataset_cls(train=train, **common)

    def _make_sample(self, raw_sample: Any, split: str, index: int) -> Sample:
        observation, target = raw_sample
        observation = self._coerce_observation(observation)
        target = self._coerce_target(target)
        return Sample(
            observation=observation,
            target=target,
            metadata={
                "node_id": self.node_spec["id"],
                "node_version": self.node_spec["version"],
                "split": split,
                "index": index,
            },
        )

    def _coerce_observation(self, observation: Any) -> torch.Tensor:
        if not isinstance(observation, torch.Tensor):
            observation = self._transform(observation)
        if observation.dtype != torch.float32:
            observation = observation.to(torch.float32)
        expected_shape = tuple(self.node_spec["input_schema"]["shape"])
        if tuple(observation.shape) != expected_shape:
            raise ValueError(
                f"Observation shape {tuple(observation.shape)} does not match {expected_shape}"
            )
        return observation

    def _coerce_target(self, target: Any) -> int | torch.Tensor:
        if isinstance(target, torch.Tensor):
            if target.ndim == 0:
                return int(target.item())
            return target
        return int(target)

    @staticmethod
    def _validate_split(split: str) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")

    def cleanup(self) -> None:
        """Delete this dataset's files from ``data_root``.

        Each torchvision dataset stores files under a stable subdirectory
        of its constructor ``root``. Rather than enumerate every filename
        (which changes across torchvision versions), this removes the
        entire subdirectory with ``shutil.rmtree(ignore_errors=True)``.

        Files under ``cache_data_root`` are never touched: cleanup only
        operates on ``data_root``. When ``cache_data_root`` is set, the
        adapter never wrote into ``data_root`` in the first place, so
        this method is effectively a no-op in that mode.
        """
        if self.cache_data_root:
            # Downloads went to the cache; data_root has nothing to clean.
            return
        key = self.node_spec.get("dataset_adapter")
        subdir = DATASET_SUBDIR.get(key)
        if subdir is None:
            return
        target = Path(self.data_root).expanduser() / subdir
        if not target.exists():
            return
        try:
            shutil.rmtree(target)
        except Exception as exc:  # pragma: no cover - defensive guardrail
            warnings.warn(
                f"Failed to clean up dataset directory {target}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
        # Clear the cached datasets so subsequent calls would re-download.
        self._split_cache.clear()


def _collate_samples(batch: list[dict]) -> dict:
    collated = {
        key: default_collate([sample[key] for sample in batch])
        for key in ["observation", "target", "metadata", "reward", "done"]
    }
    next_observations = [sample["next_observation"] for sample in batch]
    collated["next_observation"] = (
        None
        if all(value is None for value in next_observations)
        else default_collate(next_observations)
    )
    return collated
