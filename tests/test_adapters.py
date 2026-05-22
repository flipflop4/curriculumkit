from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from adapters.registry import get_adapter
from adapters.torchvision_adapter import TorchvisionAdapter
from adapters.transforms import resolve_transforms


ROOT = Path(__file__).resolve().parents[1]


class SyntheticVisionDataset(Dataset):
    def __init__(self, *args, **kwargs):
        self.transform = kwargs.get("transform")
        self.data = [
            torch.full((1, 28, 28), fill_value=i / 10, dtype=torch.float32)
            for i in range(10)
        ]
        self.targets = list(range(10))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int):
        observation = self.data[index]
        if self.transform is not None:
            try:
                observation = self.transform(observation)
            except TypeError:
                pass
        return observation, self.targets[index]


@pytest.fixture()
def mnist_node_spec() -> dict:
    with (ROOT / "nodes" / "vision" / "handwriting.mnist.json").open(
        "r", encoding="utf-8"
    ) as handle:
        node = json.load(handle)
    node["train_ratio"] = 0.8
    return node


@pytest.fixture(autouse=True)
def mock_mnist_dataset():
    with patch.dict(
        "adapters.torchvision_adapter.DATASET_REGISTRY",
        {"torchvision.mnist": SyntheticVisionDataset},
    ):
        yield


def test_resolve_transforms_returns_compose() -> None:
    resolved = resolve_transforms(["normalize_0_1", "resize_28x28"])

    assert isinstance(resolved, transforms.Compose)


def test_resolve_transforms_unknown_raises_value_error() -> None:
    with pytest.raises(ValueError, match="unknown_transform"):
        resolve_transforms(["unknown_transform"])


def test_resolve_transforms_accepts_mixed_string_and_dict() -> None:
    resolved = resolve_transforms(
        [
            "random_horizontal_flip",
            {"name": "normalize_mean_std", "mean": [0.5], "std": [0.5]},
        ]
    )

    assert isinstance(resolved, transforms.Compose)
    assert len(resolved.transforms) == 2


def test_resolve_transforms_object_form_applies_kwargs() -> None:
    pipeline = resolve_transforms(
        [{"name": "normalize_mean_std", "mean": [0.5, 0.5, 0.5], "std": [0.2, 0.2, 0.2]}]
    )

    rgb_input = torch.full((3, 4, 4), 0.6, dtype=torch.float32)
    normalized = pipeline(rgb_input)

    expected = (torch.full((3, 4, 4), 0.6) - 0.5) / 0.2
    assert torch.allclose(normalized, expected, atol=1e-6)


def test_resolve_transforms_object_form_missing_kwargs_raises() -> None:
    with pytest.raises(ValueError, match="normalize_mean_std"):
        resolve_transforms([{"name": "normalize_mean_std"}])


def test_resolve_transforms_object_form_unknown_name_raises() -> None:
    with pytest.raises(ValueError, match="unknown"):
        resolve_transforms([{"name": "unknown"}])


def test_resolve_transforms_object_form_unknown_kwarg_raises() -> None:
    with pytest.raises(ValueError, match="Unknown kwargs"):
        resolve_transforms(
            [{"name": "random_horizontal_flip", "probability": 0.25}]
        )


def test_resolve_transforms_object_form_missing_name_raises() -> None:
    with pytest.raises(ValueError, match="name"):
        resolve_transforms([{"mean": [0.5], "std": [0.5]}])


@pytest.mark.parametrize(
    "name",
    [
        "normalize_0_1",
        "normalize_imagenet",
        "normalize_cifar10",
        "normalize_cifar100",
        "resize_28x28",
        "resize_32x32",
        "resize_64x64",
        "resize_96x96",
        "resize_160x160",
        "resize_224x224",
        "center_crop_28x28",
        "center_crop_32x32",
        "random_horizontal_flip",
        "random_crop_padded_4",
        "random_rotation_15",
        "color_jitter_mild",
        "to_grayscale_1ch",
        "to_grayscale_3ch",
    ],
)
def test_each_registered_transform_resolves(name: str) -> None:
    resolved = resolve_transforms([name])

    assert isinstance(resolved, transforms.Compose)
    assert len(resolved.transforms) == 1


def test_shipped_nodes_resolve_to_non_empty_compose() -> None:
    nodes_dir = ROOT / "nodes" / "vision"
    node_files = sorted(nodes_dir.glob("*.json"))
    assert node_files, "expected at least one shipped node JSON"

    for path in node_files:
        with path.open("r", encoding="utf-8") as handle:
            spec = json.load(handle)
        resolved = resolve_transforms(spec.get("transforms", []))
        assert isinstance(resolved, transforms.Compose)
        assert len(resolved.transforms) > 0, f"empty Compose for {path.name}"


def test_normalize_imagenet_applies_imagenet_mean_std() -> None:
    pipeline = resolve_transforms(["normalize_imagenet"])
    baseline = resolve_transforms(["normalize_0_1"])

    rgb_input = torch.full((3, 8, 8), 0.5, dtype=torch.float32)
    normalized = pipeline(rgb_input)
    plain = baseline(rgb_input)

    # ImageNet normalization shifts each channel away from the raw 0.5 value.
    assert not torch.allclose(normalized, plain)
    expected_means = torch.tensor([
        (0.5 - 0.485) / 0.229,
        (0.5 - 0.456) / 0.224,
        (0.5 - 0.406) / 0.225,
    ])
    actual_means = normalized.mean(dim=(1, 2))
    assert torch.allclose(actual_means, expected_means, atol=1e-5)


def test_adapter_sample_shape_matches_mnist_spec(mnist_node_spec: dict) -> None:
    adapter = TorchvisionAdapter(mnist_node_spec)

    sample = adapter.get_sample("train", 0)

    assert tuple(sample.observation.shape) == (1, 28, 28)


def test_adapter_sample_dtype_is_float32(mnist_node_spec: dict) -> None:
    adapter = TorchvisionAdapter(mnist_node_spec)

    sample = adapter.get_sample("train", 0)

    assert sample.observation.dtype == torch.float32


def test_sample_metadata_contains_contract_fields(mnist_node_spec: dict) -> None:
    adapter = TorchvisionAdapter(mnist_node_spec)

    sample = adapter.get_sample("val", 1)

    assert sample.metadata == {
        "node_id": "vision.handwriting.mnist",
        "node_version": "1.0.0",
        "split": "val",
        "index": 1,
    }


def test_train_val_split_indices_do_not_overlap(mnist_node_spec: dict) -> None:
    adapter = TorchvisionAdapter(mnist_node_spec)

    train_dataset = adapter._get_wrapped_dataset("train")
    val_dataset = adapter._get_wrapped_dataset("val")

    assert set(train_dataset.indices).isdisjoint(set(val_dataset.indices))


def test_get_adapter_unknown_dataset_adapter_raises(mnist_node_spec: dict) -> None:
    node_spec = copy.deepcopy(mnist_node_spec)
    node_spec["dataset_adapter"] = "torchvision.unknown"

    with pytest.raises(ValueError, match="No adapter registered"):
        get_adapter(node_spec)


def test_dataloader_returns_observation_batches(mnist_node_spec: dict) -> None:
    adapter = TorchvisionAdapter(mnist_node_spec)

    batch = next(iter(adapter.get_dataloader("train", batch_size=4)))

    assert tuple(batch["observation"].shape) == (4, 1, 28, 28)
