from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft7Validator, ValidationError


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "nodes" / "schema.json"
NODE_PATHS = [
    ROOT / "nodes" / "vision" / "handwriting.mnist.json",
    ROOT / "nodes" / "vision" / "handwriting.fashion.json",
]


@pytest.fixture(scope="module")
def schema() -> dict:
    with SCHEMA_PATH.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    Draft7Validator.check_schema(loaded)
    return loaded


@pytest.fixture()
def valid_node() -> dict:
    with NODE_PATHS[0].open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate(schema: dict, node: dict) -> None:
    Draft7Validator(schema).validate(node)


def test_canonical_nodes_pass_schema_validation(schema: dict) -> None:
    for path in sorted((ROOT / "nodes").glob("**/*.json")):
        if path.name == "schema.json":
            continue
        with path.open("r", encoding="utf-8") as handle:
            validate(schema, json.load(handle))


def test_missing_required_field_fails_with_descriptive_error(schema: dict, valid_node: dict) -> None:
    node = copy.deepcopy(valid_node)
    del node["dataset_source"]

    with pytest.raises(ValidationError, match="required property"):
        validate(schema, node)


def test_invalid_id_pattern_fails(schema: dict, valid_node: dict) -> None:
    node = copy.deepcopy(valid_node)
    node["id"] = "vision"

    with pytest.raises(ValidationError, match="does not match"):
        validate(schema, node)


def test_invalid_semver_fails(schema: dict, valid_node: dict) -> None:
    node = copy.deepcopy(valid_node)
    node["version"] = "1.0"

    with pytest.raises(ValidationError, match="does not match"):
        validate(schema, node)


def test_difficulty_outside_range_fails(schema: dict, valid_node: dict) -> None:
    node = copy.deepcopy(valid_node)
    node["difficulty"] = 1.2

    with pytest.raises(ValidationError, match="greater than the maximum"):
        validate(schema, node)


def test_unknown_modality_fails(schema: dict, valid_node: dict) -> None:
    node = copy.deepcopy(valid_node)
    node["modality"] = "image"

    with pytest.raises(ValidationError, match="is not one of"):
        validate(schema, node)


def test_generator_null_passes(schema: dict, valid_node: dict) -> None:
    node = copy.deepcopy(valid_node)
    node["generator"] = None

    validate(schema, node)


def test_evaluation_competencies_object_passes(schema: dict, valid_node: dict) -> None:
    node = copy.deepcopy(valid_node)
    node["evaluation"]["competencies"] = {"vision.handwriting.recognition": 0.92}

    validate(schema, node)


def test_object_form_transforms_pass(schema: dict, valid_node: dict) -> None:
    node = copy.deepcopy(valid_node)
    node["transforms"] = [
        "random_horizontal_flip",
        {"name": "normalize_mean_std", "mean": [0.5], "std": [0.5]},
    ]

    validate(schema, node)


def test_object_form_transforms_missing_name_fails(
    schema: dict, valid_node: dict
) -> None:
    node = copy.deepcopy(valid_node)
    node["transforms"] = [{"mean": [0.5], "std": [0.5]}]

    with pytest.raises(ValidationError):
        validate(schema, node)


def test_evaluation_metric_kwargs_object_passes(schema: dict, valid_node: dict) -> None:
    node = copy.deepcopy(valid_node)
    node["evaluation"]["metric"] = "top_k_accuracy"
    node["evaluation"]["metric_kwargs"] = {"k": 5}

    validate(schema, node)


def test_evaluation_unknown_field_fails(schema: dict, valid_node: dict) -> None:
    node = copy.deepcopy(valid_node)
    node["evaluation"]["unknown_field"] = "anything"

    with pytest.raises(ValidationError):
        validate(schema, node)
