from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset, random_split

from adapters.base import BaseAdapter, Sample


class _CartPoleTransitionDataset(Dataset):
    def __init__(self, size: int, seed: int):
        try:
            import gymnasium as gym
        except ImportError as exc:
            raise ImportError(
                "GymCartPoleAdapter requires the optional 'gymnasium' package."
            ) from exc
        self.rows = []
        env = gym.make("CartPole-v1")
        observation, _ = env.reset(seed=seed)
        for index in range(size):
            action = env.action_space.sample()
            next_observation, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            self.rows.append(
                (
                    torch.tensor(observation, dtype=torch.float32),
                    int(action),
                    float(reward),
                    done,
                    torch.tensor(next_observation, dtype=torch.float32),
                )
            )
            observation = env.reset()[0] if done else next_observation
        env.close()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        return self.rows[index]


class _GymDatasetWrapper(Dataset):
    def __init__(self, adapter: "GymCartPoleAdapter", dataset, split: str):
        self.adapter = adapter
        self.dataset = dataset
        self.split = split

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict:
        return self.adapter._make_sample(self.dataset[index], self.split, index).as_dict()


class GymCartPoleAdapter(BaseAdapter):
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
            source = _CartPoleTransitionDataset(
                size=int(self.node_spec.get("generator", {}).get("transitions", 1000)),
                seed=self.seed,
            )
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
                "test": val_dataset,
            }
        return _GymDatasetWrapper(self, self._split_cache[split], split)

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

    def _make_sample(self, raw_sample, split: str, index: int) -> Sample:
        observation, action, reward, done, next_observation = raw_sample
        return Sample(
            observation=observation,
            target=action,
            reward=reward,
            done=done,
            next_observation=next_observation,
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
