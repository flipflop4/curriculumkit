from __future__ import annotations

import json
from pathlib import Path

import pytest

from adapters.registry import ADAPTER_REGISTRY
from sdk.validate_node import validate_node


ROOT = Path(__file__).resolve().parents[1]
NODES_DIR = ROOT / "nodes" / "vision"

# (filename, expected id, expected input shape)
EXPANSION_NODES = [
    ("handwriting.kmnist.json", "vision.handwriting.kmnist", [1, 28, 28]),
    ("handwriting.qmnist.json", "vision.handwriting.qmnist", [1, 28, 28]),
    ("handwriting.usps.json", "vision.handwriting.usps", [1, 28, 28]),
    (
        "handwriting.emnist.letters.json",
        "vision.handwriting.emnist.letters",
        [1, 28, 28],
    ),
    ("handwriting.semeion.json", "vision.handwriting.semeion", [1, 28, 28]),
    ("classification.svhn.json", "vision.classification.svhn", [3, 32, 32]),
    ("classification.cifar100.json", "vision.classification.cifar100", [3, 32, 32]),
    ("classification.stl10.json", "vision.classification.stl10", [3, 96, 96]),
    ("recognition.omniglot.json", "vision.recognition.omniglot", [1, 64, 64]),
    ("classification.gtsrb.json", "vision.classification.gtsrb", [3, 32, 32]),
    ("classification.imagenette.json", "vision.classification.imagenette", [3, 160, 160]),
    ("classification.flowers102.json", "vision.classification.flowers102", [3, 224, 224]),
    ("classification.food101.json", "vision.classification.food101", [3, 224, 224]),
    ("classification.dtd.json", "vision.classification.dtd", [3, 224, 224]),
    ("classification.eurosat.json", "vision.classification.eurosat", [3, 64, 64]),
    (
        "classification.oxfordiiitpet.json",
        "vision.classification.oxfordiiitpet",
        [3, 224, 224],
    ),
]


def _load_node(filename: str) -> dict:
    with (NODES_DIR / filename).open("r", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.mark.parametrize("filename, expected_id, expected_shape", EXPANSION_NODES)
def test_node_passes_schema_validation(
    filename: str, expected_id: str, expected_shape: list[int]
) -> None:
    node = validate_node(NODES_DIR / filename)
    assert node["id"] == expected_id


@pytest.mark.parametrize("filename, expected_id, expected_shape", EXPANSION_NODES)
def test_node_input_shape_matches_expected(
    filename: str, expected_id: str, expected_shape: list[int]
) -> None:
    node = _load_node(filename)
    assert node["input_schema"]["shape"] == expected_shape


@pytest.mark.parametrize("filename, expected_id, expected_shape", EXPANSION_NODES)
def test_node_dataset_adapter_is_registered(
    filename: str, expected_id: str, expected_shape: list[int]
) -> None:
    node = _load_node(filename)
    assert node["dataset_adapter"] in ADAPTER_REGISTRY
