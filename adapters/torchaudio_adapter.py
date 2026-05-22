from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset, random_split

from adapters.base import BaseAdapter, Sample


class _AudioDatasetWrapper(Dataset):
    def __init__(self, adapter: "TorchaudioSpeechCommandsAdapter", dataset, split: str):
        self.adapter = adapter
        self.dataset = dataset
        self.split = split

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict:
        return self.adapter._make_sample(self.dataset[index], self.split, index).as_dict()


class TorchaudioSpeechCommandsAdapter(BaseAdapter):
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
        self._labels: dict[str, int] | None = None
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
        return _AudioDatasetWrapper(self, self._split_cache[split], split)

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
        return self._make_sample(self._split_cache[split][index], split, index)

    def _build_splits(self) -> None:
        try:
            from torchaudio.datasets import SPEECHCOMMANDS
        except ImportError as exc:
            raise ImportError(
                "TorchaudioSpeechCommandsAdapter requires the optional "
                "'torchaudio' package."
            ) from exc

        source = SPEECHCOMMANDS(root=self._effective_root, download=True, subset="training")
        test_source = SPEECHCOMMANDS(root=self._effective_root, download=True, subset="testing")
        labels = sorted({item[2] for item in source})
        self._labels = {label: index for index, label in enumerate(labels)}
        train_ratio = float(self.node_spec.get("train_ratio", 0.8))
        train_size = int(len(source) * train_ratio)
        val_size = len(source) - train_size
        generator = torch.Generator().manual_seed(self.seed)
        train_dataset, val_dataset = random_split(
            source, [train_size, val_size], generator=generator
        )
        self._split_cache = {
            "train": train_dataset,
            "val": val_dataset,
            "test": test_source,
        }

    def _make_sample(self, raw_sample, split: str, index: int) -> Sample:
        waveform, sample_rate, label, *_ = raw_sample
        expected = int(self.node_spec["input_schema"]["shape"][1])
        if sample_rate != 16000:
            raise ValueError("SpeechCommands nodes expect 16 kHz audio.")
        waveform = waveform.to(torch.float32)
        if waveform.shape[-1] < expected:
            waveform = torch.nn.functional.pad(waveform, (0, expected - waveform.shape[-1]))
        waveform = waveform[..., :expected]
        if self._labels is None:
            self._labels = {label: 0}
        return Sample(
            observation=waveform,
            target=int(self._labels[label]),
            metadata={
                "node_id": self.node_spec["id"],
                "node_version": self.node_spec["version"],
                "split": split,
                "index": index,
                "label": label,
            },
        )

    @staticmethod
    def _validate_split(split: str) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")
