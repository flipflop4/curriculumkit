from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft7Validator, ValidationError


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "nodes" / "schema.json"
MNIST_PATH = ROOT / "nodes" / "vision" / "handwriting.mnist.json"


@pytest.fixture(scope="module")
def schema() -> dict:
    with SCHEMA_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture()
def base_node() -> dict:
    with MNIST_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate(schema: dict, node: dict) -> None:
    Draft7Validator(schema).validate(node)


NEW_MODALITIES = [
    "symbolic",
    "memory",
    "multimodal",
    "tooluse",
    "meta",
    "structural",
    "social",
]


NEW_TASKS = [
    "sequence_recall",
    "few_shot",
    "tool_use",
    "alignment",
    "interactive",
]


@pytest.mark.parametrize("modality", NEW_MODALITIES)
def test_new_modalities_validate(schema: dict, base_node: dict, modality: str) -> None:
    node = copy.deepcopy(base_node)
    node["modality"] = modality
    validate(schema, node)


@pytest.mark.parametrize("task", NEW_TASKS)
def test_new_tasks_validate(schema: dict, base_node: dict, task: str) -> None:
    node = copy.deepcopy(base_node)
    node["task"] = task
    validate(schema, node)


def test_category_field_validates(schema: dict, base_node: dict) -> None:
    for category in [
        "perceptual",
        "motor",
        "cognitive",
        "structural",
        "social",
        "self_modification",
    ]:
        node = copy.deepcopy(base_node)
        node["category"] = category
        validate(schema, node)


def test_invalid_category_fails(schema: dict, base_node: dict) -> None:
    node = copy.deepcopy(base_node)
    node["category"] = "not_a_real_category"
    with pytest.raises(ValidationError):
        validate(schema, node)


def test_phase_field_validates(schema: dict, base_node: dict) -> None:
    for phase in range(1, 7):
        node = copy.deepcopy(base_node)
        node["phase"] = phase
        validate(schema, node)


def test_phase_outside_range_fails(schema: dict, base_node: dict) -> None:
    node = copy.deepcopy(base_node)
    node["phase"] = 0
    with pytest.raises(ValidationError):
        validate(schema, node)

    node = copy.deepcopy(base_node)
    node["phase"] = 7
    with pytest.raises(ValidationError):
        validate(schema, node)


def test_pressures_field_validates(schema: dict, base_node: dict) -> None:
    node = copy.deepcopy(base_node)
    node["pressures"] = ["interference", "compression", "custom_label"]
    validate(schema, node)


def test_pressures_must_be_strings(schema: dict, base_node: dict) -> None:
    node = copy.deepcopy(base_node)
    node["pressures"] = [{"name": "interference"}]
    with pytest.raises(ValidationError):
        validate(schema, node)


def test_absent_taxonomy_fields_still_validate(schema: dict, base_node: dict) -> None:
    node = copy.deepcopy(base_node)
    node.pop("category", None)
    node.pop("phase", None)
    node.pop("pressures", None)
    validate(schema, node)


def test_load_node_returns_taxonomy_when_present() -> None:
    from core.node_loader import load_node

    node = load_node("vision.handwriting.mnist")
    assert node["category"] == "perceptual"
    assert node["phase"] == 1


def test_all_shipped_nodes_carry_category_and_phase() -> None:
    # Developmental nodes (Wave A onwards) use the two-axis loop / knowledge_domain
    # discipline plus expected_curve instead of the older `phase` enum, which is
    # why `phase` is optional in the schema. Older categories still carry it.
    for path in sorted((ROOT / "nodes").glob("**/*.json")):
        if path.name == "schema.json":
            continue
        with path.open("r", encoding="utf-8") as handle:
            node = json.load(handle)
        assert "category" in node, f"{path} missing category"
        if node.get("category") == "developmental":
            assert "loop" in node, f"{path} missing developmental loop"
            assert "knowledge_domain" in node, f"{path} missing knowledge_domain"
            continue
        assert "phase" in node, f"{path} missing phase"
