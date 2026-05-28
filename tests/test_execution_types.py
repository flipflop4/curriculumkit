from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft7Validator, ValidationError

import core.engine as engine_module
from core.engine import CurriculumEngine
from core.exceptions import (
    CurriculumConfigError,
    NodeExecutionTypeNotImplementedError,
)
import torch


ROOT = Path(__file__).resolve().parents[1]
MNIST_PATH = ROOT / "nodes" / "vision" / "handwriting.mnist.json"
SCHEMA_PATH = ROOT / "nodes" / "schema.json"


class SimpleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(784, 10)

    def forward(self, x):
        return self.linear(x)


def _base_node() -> dict:
    with MNIST_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _schema() -> dict:
    with SCHEMA_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _patch_stage(monkeypatch, node: dict) -> None:
    monkeypatch.setattr(engine_module, "load_node", lambda stage_id: copy.deepcopy(node))


def test_shipped_nodes_default_to_dataset_execution_type() -> None:
    # Developmental probe nodes (Wave A onwards) are deliberately environment-typed
    # and exercise the dispatch stubs added in Task 36.
    for path in sorted((ROOT / "nodes").glob("**/*.json")):
        if path.name == "schema.json":
            continue
        with path.open("r", encoding="utf-8") as handle:
            node = json.load(handle)
        if node.get("category") == "developmental":
            continue
        assert node.get("node_execution_type", "dataset") == "dataset"


def test_environment_execution_stub_raises_at_stage_load(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    node = _base_node()
    node.update(
        {
            "id": "development.environment.stub",
            "dataset_adapter": "_stub.environment",
            "node_execution_type": "environment",
            "prerequisites": [],
        }
    )
    _patch_stage(monkeypatch, node)

    with pytest.raises(NodeExecutionTypeNotImplementedError) as excinfo:
        CurriculumEngine().run(
            ["development.environment.stub"],
            model=SimpleModel(),
            max_epochs=1,
            checkpoint_dir=tmp_path,
            save_checkpoints=False,
        )

    message = str(excinfo.value)
    assert "development.environment.stub" in message
    assert "environment" in message
    assert "no concrete execution adapter" in message


def test_cohort_execution_stub_raises_at_stage_load(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    node = _base_node()
    node.update(
        {
            "id": "development.cohort.stub",
            "dataset_adapter": "_stub.cohort",
            "node_execution_type": "cohort",
            "requires_model_factory": True,
            "prerequisites": [],
        }
    )
    _patch_stage(monkeypatch, node)

    with pytest.raises(NodeExecutionTypeNotImplementedError) as excinfo:
        CurriculumEngine().run(
            ["development.cohort.stub"],
            model=SimpleModel,
            max_epochs=1,
            checkpoint_dir=tmp_path,
            save_checkpoints=False,
        )

    message = str(excinfo.value)
    assert "development.cohort.stub" in message
    assert "cohort" in message
    assert "no concrete execution adapter" in message


def test_cohort_execution_requires_model_factory_flag(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    node = _base_node()
    node.update(
        {
            "id": "development.cohort.stub",
            "dataset_adapter": "_stub.cohort",
            "node_execution_type": "cohort",
            "prerequisites": [],
        }
    )
    _patch_stage(monkeypatch, node)

    with pytest.raises(CurriculumConfigError, match="requires_model_factory: true"):
        CurriculumEngine().run(
            ["development.cohort.stub"],
            model=SimpleModel,
            max_epochs=1,
            checkpoint_dir=tmp_path,
            save_checkpoints=False,
        )


def test_cohort_schema_requires_model_factory_true() -> None:
    validator = Draft7Validator(_schema())
    node = _base_node()
    node.update(
        {
            "dataset_adapter": "_stub.cohort",
            "node_execution_type": "cohort",
        }
    )

    with pytest.raises(ValidationError):
        validator.validate(node)

    node["requires_model_factory"] = True
    validator.validate(node)
