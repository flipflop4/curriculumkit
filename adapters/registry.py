from __future__ import annotations

from adapters.base import BaseAdapter
from adapters.torchvision_adapter import TorchvisionAdapter


ADAPTER_REGISTRY = {
    "torchvision.mnist": TorchvisionAdapter,
    "torchvision.fashionmnist": TorchvisionAdapter,
    "torchvision.cifar10": TorchvisionAdapter,
    "torchvision.kmnist": TorchvisionAdapter,
    "torchvision.qmnist": TorchvisionAdapter,
    "torchvision.usps": TorchvisionAdapter,
    "torchvision.emnist_letters": TorchvisionAdapter,
    "torchvision.semeion": TorchvisionAdapter,
    "torchvision.svhn": TorchvisionAdapter,
    "torchvision.cifar100": TorchvisionAdapter,
    "torchvision.stl10": TorchvisionAdapter,
    "torchvision.omniglot": TorchvisionAdapter,
    "torchvision.gtsrb": TorchvisionAdapter,
}


def get_adapter(node_spec: dict, **kwargs) -> BaseAdapter:
    key = node_spec["dataset_adapter"]
    if key not in ADAPTER_REGISTRY:
        raise ValueError(f"No adapter registered for '{key}'")
    return ADAPTER_REGISTRY[key](node_spec, **kwargs)
