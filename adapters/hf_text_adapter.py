from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, random_split

from adapters.base import BaseAdapter, Sample


class _HFDatasetWrapper(Dataset):
    def __init__(self, adapter: "HFTextAdapter", dataset, split: str):
        self.adapter = adapter
        self.dataset = dataset
        self.split = split

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict:
        return self.adapter._make_sample(self.dataset[index], self.split, index).as_dict()


class HFTextAdapter(BaseAdapter):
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
        **kwargs,
    ):
        super().__init__(node_spec, data_root, cache_data_root=cache_data_root)
        self.seed = 42 if seed is None else seed
        self._split_cache: dict[str, Dataset] = {}
        self._dataloader_kwargs = {
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "persistent_workers": persistent_workers if num_workers > 0 else False,
        }
        if prefetch_factor is not None and num_workers > 0:
            self._dataloader_kwargs["prefetch_factor"] = prefetch_factor

    def get_dataset(self, split: str) -> Dataset:
        self._validate_split(split)
        if split not in self._split_cache:
            self._build_splits()
        return _HFDatasetWrapper(self, self._split_cache[split], split)

    def get_dataloader(
        self, split: str, batch_size: int = 32, shuffle: bool = True
    ) -> DataLoader:
        if split != "train":
            shuffle = False
        return DataLoader(
            self.get_dataset(split),
            batch_size=batch_size,
            shuffle=shuffle,
            **self._dataloader_kwargs,
        )

    def get_sample(self, split: str, index: int) -> Sample:
        self.get_dataset(split)
        row = self._split_cache[split][index]
        return self._make_sample(row, split, index)

    def _build_splits(self) -> None:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "HFTextAdapter requires the optional 'datasets' package. "
                "Install it before running Hugging Face text nodes."
            ) from exc

        adapter_key = self.node_spec["dataset_adapter"]
        dataset_name = {
            "hf.ag_news": "ag_news",
            "hf.imdb": "imdb",
        }[adapter_key]
        cache_dir = self._effective_root
        train_source = load_dataset(dataset_name, split="train", cache_dir=cache_dir)
        test_source = load_dataset(dataset_name, split="test", cache_dir=cache_dir)
        train_ratio = float(self.node_spec.get("train_ratio", 0.8))
        train_size = int(len(train_source) * train_ratio)
        val_size = len(train_source) - train_size
        generator = torch.Generator().manual_seed(self.seed)
        train_dataset, val_dataset = random_split(
            train_source, [train_size, val_size], generator=generator
        )
        self._split_cache = {
            "train": train_dataset,
            "val": val_dataset,
            "test": test_source,
        }

    def _make_sample(self, row: dict[str, Any], split: str, index: int) -> Sample:
        text_key = "text"
        if "text" not in row and "content" in row:
            text_key = "content"
        observation = _byte_vector(str(row[text_key]), self.node_spec["input_schema"]["shape"][0])
        return Sample(
            observation=observation,
            target=int(row["label"]),
            metadata={
                "node_id": self.node_spec["id"],
                "node_version": self.node_spec["version"],
                "split": split,
                "index": index,
            },
        )

    @staticmethod
    def _validate_split(split: str) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")


def _byte_vector(text: str, length: int) -> torch.Tensor:
    encoded = text.encode("utf-8", errors="ignore")[:length]
    vector = torch.zeros(length, dtype=torch.float32)
    if encoded:
        vector[: len(encoded)] = torch.tensor(list(encoded), dtype=torch.float32) / 255.0
    return vector
