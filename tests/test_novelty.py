from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import Dataset

from adapters.base import HoldoutFilterDataset, apply_holdout_filter
from adapters.torchvision_adapter import TorchvisionAdapter


ROOT = Path(__file__).resolve().parents[1]


class SyntheticTenClassDataset(Dataset):
    """A small in-memory dataset with 10 classes for OOD tests.

    Constructor signature accepts torchvision's kwargs (``root``, ``download``,
    ``train``, ``transform``) so it can be slotted into
    ``DATASET_REGISTRY`` without code changes. ``targets`` is exposed for the
    label fast-path inside :class:`HoldoutFilterDataset`.
    """

    def __init__(self, *args, **kwargs):
        self.transform = kwargs.get("transform")
        # Five samples per class across 10 classes for a deterministic
        # population that still has enough mass to survive an 80/20 split.
        labels = [cls for cls in range(10) for _ in range(5)]
        self.data = [
            torch.full((3, 32, 32), fill_value=label / 10.0, dtype=torch.float32)
            for label in labels
        ]
        self.targets = labels

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        observation = self.data[index]
        if self.transform is not None:
            try:
                observation = self.transform(observation)
            except TypeError:
                pass
        return observation, self.targets[index]


@pytest.fixture()
def holdout_node_spec() -> dict:
    path = ROOT / "nodes" / "structural" / "novelty.cifar10_holdout.v1.json"
    with path.open("r", encoding="utf-8") as handle:
        node = json.load(handle)
    node["train_ratio"] = 0.8
    return node


def test_holdout_filter_helper_strips_holdout_labels() -> None:
    dataset = SyntheticTenClassDataset()
    filtered = HoldoutFilterDataset(dataset, [8, 9])

    labels = {dataset[filtered._indices[i]][1] for i in range(len(filtered))}
    assert labels.isdisjoint({8, 9})
    # All 10 classes had 5 samples; holding out 2 should remove 10 of 50.
    assert len(filtered) == len(dataset) - 10


def test_apply_holdout_filter_is_train_only() -> None:
    dataset = SyntheticTenClassDataset()
    spec = {"holdout_classes": [8, 9]}

    train = apply_holdout_filter(dataset, spec, "train")
    val = apply_holdout_filter(dataset, spec, "val")
    test = apply_holdout_filter(dataset, spec, "test")

    assert isinstance(train, HoldoutFilterDataset)
    assert val is dataset
    assert test is dataset


def test_apply_holdout_filter_is_noop_without_holdout_classes() -> None:
    dataset = SyntheticTenClassDataset()
    assert apply_holdout_filter(dataset, {}, "train") is dataset
    assert apply_holdout_filter(dataset, {"holdout_classes": []}, "train") is dataset


def test_torchvision_adapter_train_excludes_holdout_val_includes(holdout_node_spec):
    with patch.dict(
        "adapters.torchvision_adapter.DATASET_REGISTRY",
        {"torchvision.cifar10": SyntheticTenClassDataset},
    ):
        adapter = TorchvisionAdapter(holdout_node_spec, data_root="/tmp/curriculumkit-novelty")

        train_dataset = adapter.get_dataset("train")
        val_dataset = adapter.get_dataset("val")

        train_labels = {int(train_dataset[i]["target"]) for i in range(len(train_dataset))}
        val_labels = {int(val_dataset[i]["target"]) for i in range(len(val_dataset))}

    # Train must not contain any held-out class.
    assert train_labels.isdisjoint({8, 9})
    # Val must include held-out classes for OOD evaluation to be meaningful.
    # With the 80/20 split and 5 samples per class some classes can land
    # entirely in train, so we assert at least one of the held-out classes
    # shows up in val (in practice both do for the seeded split).
    assert val_labels & {8, 9}


def test_holdout_classes_field_passes_schema_validation():
    from jsonschema import Draft7Validator

    with (ROOT / "nodes" / "schema.json").open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    with (ROOT / "nodes" / "structural" / "novelty.cifar10_holdout.v1.json").open(
        "r", encoding="utf-8"
    ) as handle:
        node = json.load(handle)

    Draft7Validator(schema).validate(node)


def test_holdout_classes_must_be_integer_list_in_schema():
    from jsonschema import Draft7Validator, ValidationError

    with (ROOT / "nodes" / "schema.json").open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    with (ROOT / "nodes" / "structural" / "novelty.cifar10_holdout.v1.json").open(
        "r", encoding="utf-8"
    ) as handle:
        node = json.load(handle)
    bad = copy.deepcopy(node)
    bad["holdout_classes"] = ["eight", "nine"]

    with pytest.raises(ValidationError):
        Draft7Validator(schema).validate(bad)
