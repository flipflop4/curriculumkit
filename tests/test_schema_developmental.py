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
        loaded = json.load(handle)
    Draft7Validator.check_schema(loaded)
    return loaded


@pytest.fixture()
def base_node() -> dict:
    with MNIST_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate(schema: dict, node: dict) -> None:
    Draft7Validator(schema).validate(node)


def test_all_shipped_nodes_still_validate(schema: dict) -> None:
    for path in sorted((ROOT / "nodes").glob("**/*.json")):
        if path.name == "schema.json":
            continue
        with path.open("r", encoding="utf-8") as handle:
            validate(schema, json.load(handle))


def test_developmental_fields_validate(schema: dict, base_node: dict) -> None:
    node = copy.deepcopy(base_node)
    node.update(
        {
            "category": "developmental",
            "loop": "prediction",
            "loop_step": "surprise",
            "knowledge_domain": "physics_intuitive",
            "induced_capability": "object_persists_through_occlusion",
            "near_train": ["world.visual_diet.babyview_like.v1"],
            "far_transfer": [
                "world.contact_causality.synthetic3d.v1",
                "agency.affordance.body_tool_extension.v1",
            ],
            "expected_curve": {
                "metric": "surprise_separation_impossible_vs_unusual",
                "shape": "monotonic_rise_then_plateau",
                "checkpoints": [10000, 50000, 200000],
            },
            "shortcut_risk": "frame_continuity_heuristic_without_3d_model",
            "regression_probe": "scene.persistence.adversarial.v1",
            "introspection_required": ["estimate_surprise", "predict_confidence"],
            "node_execution_type": "environment",
        }
    )

    validate(schema, node)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("loop", "not_a_loop"),
        ("knowledge_domain", "language"),
        ("node_execution_type", "live_robot"),
    ],
)
def test_developmental_enums_reject_unknown_values(
    schema: dict, base_node: dict, field: str, value: str
) -> None:
    node = copy.deepcopy(base_node)
    node[field] = value

    with pytest.raises(ValidationError):
        validate(schema, node)


def test_expected_curve_rejects_unknown_shape(schema: dict, base_node: dict) -> None:
    node = copy.deepcopy(base_node)
    node["expected_curve"] = {
        "metric": "surprise_separation",
        "shape": "straight_line",
        "checkpoints": [0, 100],
    }

    with pytest.raises(ValidationError):
        validate(schema, node)


def test_expected_curve_rejects_extra_fields(schema: dict, base_node: dict) -> None:
    node = copy.deepcopy(base_node)
    node["expected_curve"] = {
        "metric": "surprise_separation",
        "shape": "monotonic_rise",
        "checkpoints": [0, 100],
        "owner": "world-model-team",
    }

    with pytest.raises(ValidationError):
        validate(schema, node)


def test_expected_curve_checkpoints_must_be_nonnegative(
    schema: dict, base_node: dict
) -> None:
    node = copy.deepcopy(base_node)
    node["expected_curve"] = {
        "metric": "surprise_separation",
        "shape": "monotonic_rise",
        "checkpoints": [-1],
    }

    with pytest.raises(ValidationError):
        validate(schema, node)


def test_introspection_required_rejects_unknown_capability(
    schema: dict, base_node: dict
) -> None:
    node = copy.deepcopy(base_node)
    node["introspection_required"] = ["read_thoughts"]

    with pytest.raises(ValidationError):
        validate(schema, node)


def test_transfer_node_ids_must_match_node_pattern(schema: dict, base_node: dict) -> None:
    node = copy.deepcopy(base_node)
    node["near_train"] = ["world"]

    with pytest.raises(ValidationError):
        validate(schema, node)
