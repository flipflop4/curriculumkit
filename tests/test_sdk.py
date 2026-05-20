from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from adapters.base import Sample
from sdk.check_adapter import check_adapter
from sdk.cli import main as cli_main
from sdk.new_node import create_node
from sdk.validate_node import validate_node, validate_node_report


ROOT = Path(__file__).resolve().parents[1]


class MockAdapter:
    def __init__(self, node_spec: dict, wrong_shape: bool = False):
        self.node_spec = node_spec
        self.wrong_shape = wrong_shape

    def get_sample(self, split: str, index: int) -> Sample:
        shape = (1, 32, 32) if self.wrong_shape else tuple(self.node_spec["input_schema"]["shape"])
        return Sample(
            observation=torch.zeros(shape, dtype=torch.float32),
            target=0,
            metadata={"node_id": self.node_spec["id"]},
        )


def test_new_node_creates_valid_file(tmp_path) -> None:
    out = tmp_path / "test_node.json"

    cli_main([
        "new-node",
        "--modality",
        "vision",
        "--id",
        "vision.test.node",
        "--out",
        str(out),
    ])

    assert out.exists()


def test_generated_file_passes_schema_validation(tmp_path) -> None:
    out = create_node("vision", "vision.test.node", tmp_path / "test_node.json")

    node = validate_node(out)

    assert node["id"] == "vision.test.node"


def test_generated_file_contains_no_note_keys(tmp_path) -> None:
    out = create_node("vision", "vision.test.node", tmp_path / "test_node.json")
    text = out.read_text(encoding="utf-8")

    assert "__note" not in text


def test_validate_canonical_mnist_exits_zero(capsys) -> None:
    code = cli_main(["validate", "nodes/vision/handwriting.mnist.json"])

    assert code == 0
    assert "Schema valid" in capsys.readouterr().out


def test_validate_malformed_json_exits_one_and_prints_field(tmp_path, capsys) -> None:
    malformed = tmp_path / "bad.json"
    malformed.write_text('{"id": "vision"}', encoding="utf-8")

    code = cli_main(["validate", str(malformed)])

    captured = capsys.readouterr()
    assert code == 1
    assert "required property" in captured.err


def test_validate_unregistered_adapter_warns(tmp_path) -> None:
    source = ROOT / "nodes" / "vision" / "handwriting.mnist.json"
    node = json.loads(source.read_text(encoding="utf-8"))
    node["dataset_adapter"] = "custom.adapter"
    path = tmp_path / "custom.json"
    path.write_text(json.dumps(node), encoding="utf-8")

    code, lines = validate_node_report(path, check_url=False)

    assert code == 0
    assert any("not registered" in line for line in lines)


def test_check_adapter_with_mock_adapter_returns_correct_output(capsys) -> None:
    with patch("sdk.check_adapter.get_adapter", lambda node: MockAdapter(node)):
        code = cli_main([
            "check-adapter",
            "nodes/vision/handwriting.mnist.json",
            "--samples",
            "2",
        ])

    assert code == 0
    assert "2/2 samples valid" in capsys.readouterr().out


def test_check_adapter_wrong_shape_prints_clear_error() -> None:
    with patch("sdk.check_adapter.get_adapter", lambda node: MockAdapter(node, wrong_shape=True)):
        code, lines = check_adapter("nodes/vision/handwriting.mnist.json", samples=1)

    assert code == 1
    assert any("Sample shape" in line for line in lines)
