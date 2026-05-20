from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import Dataset

from adapters.registry import ADAPTER_REGISTRY
from adapters.torchvision_adapter import TorchvisionAdapter
from sdk.validate_node import validate_node


ROOT = Path(__file__).resolve().parents[1]
CIFAR_NODE_PATH = ROOT / "nodes" / "vision" / "classification.cifar10.json"


class SyntheticCIFAR10(Dataset):
    def __init__(self, *args, **kwargs):
        self.transform = kwargs.get("transform")
        self.data = [torch.zeros((3, 32, 32), dtype=torch.float32) for _ in range(10)]
        self.targets = list(range(10))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int):
        observation = self.data[index]
        if self.transform is not None:
            observation = self.transform(observation)
        return observation, self.targets[index]


def load_cifar_node() -> dict:
    with CIFAR_NODE_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def test_cifar10_node_passes_schema_validation() -> None:
    node = validate_node(CIFAR_NODE_PATH)

    assert node["id"] == "vision.classification.cifar10"


def test_cifar10_input_schema_is_rgb_32x32() -> None:
    node = load_cifar_node()

    assert node["input_schema"]["shape"] == [3, 32, 32]


def test_cifar10_adapter_returns_rgb_32x32_samples() -> None:
    node = load_cifar_node()
    with patch.dict(
        "adapters.torchvision_adapter.DATASET_REGISTRY",
        {"torchvision.cifar10": SyntheticCIFAR10},
    ):
        sample = TorchvisionAdapter(node).get_sample("train", 0)

    assert tuple(sample.observation.shape) == (3, 32, 32)


def test_cifar10_adapter_returns_float32_samples() -> None:
    node = load_cifar_node()
    with patch.dict(
        "adapters.torchvision_adapter.DATASET_REGISTRY",
        {"torchvision.cifar10": SyntheticCIFAR10},
    ):
        sample = TorchvisionAdapter(node).get_sample("train", 0)

    assert sample.observation.dtype == torch.float32


def test_cifar10_dataset_adapter_is_registered() -> None:
    assert "torchvision.cifar10" in ADAPTER_REGISTRY
