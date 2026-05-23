from __future__ import annotations

import json
from pathlib import Path

from sdk.cli import main as cli_main
from sdk.doctor import doctor_report
from sdk.validate_node import validate_node_report


ROOT = Path(__file__).resolve().parents[1]
MNIST_PATH = ROOT / "nodes" / "vision" / "handwriting.mnist.json"


def _developmental_node() -> dict:
    node = json.loads(MNIST_PATH.read_text(encoding="utf-8"))
    node.update(
        {
            "category": "developmental",
            "loop": "prediction",
            "knowledge_domain": "vision_world",
            "induced_capability": "recognise stable handwritten digits",
            "near_train": ["vision.handwriting.mnist"],
            "far_transfer": [],
            "expected_curve": {
                "metric": "accuracy",
                "shape": "monotonic_rise",
                "checkpoints": [1],
            },
            "shortcut_risk": "memorising digit texture statistics",
            "regression_probe": "vision.handwriting.mnist",
            "introspection_required": ["predict_confidence"],
        }
    )
    return node


def _write_node(tmp_path: Path, node: dict) -> Path:
    path = tmp_path / "node.json"
    path.write_text(json.dumps(node), encoding="utf-8")
    return path


def test_developmental_validate_fails_without_expected_curve(tmp_path) -> None:
    node = _developmental_node()
    del node["expected_curve"]
    path = _write_node(tmp_path, node)

    code, lines = validate_node_report(path, check_url=False)

    assert code == 1
    assert any("vision.handwriting.mnist.expected_curve" in line for line in lines)


def test_developmental_validate_fails_unknown_introspection(tmp_path) -> None:
    node = _developmental_node()
    node["introspection_required"] = ["nonsense"]
    path = _write_node(tmp_path, node)

    code, lines = validate_node_report(path, check_url=False)

    assert code == 1
    assert any("introspection_required" in line and "nonsense" in line for line in lines)


def test_developmental_validate_warns_for_missing_regression_probe(tmp_path) -> None:
    node = _developmental_node()
    node["regression_probe"] = "vision.future.regression_probe"
    path = _write_node(tmp_path, node)

    code, lines = validate_node_report(path, check_url=False)

    assert code == 0
    assert any("regression_probe" in line and "does not exist yet" in line for line in lines)


def test_non_developmental_node_skips_developmental_discipline(tmp_path) -> None:
    node = json.loads(MNIST_PATH.read_text(encoding="utf-8"))
    path = _write_node(tmp_path, node)

    code, lines = validate_node_report(path, check_url=False)

    assert code == 0
    assert not any("Developmental discipline" in line for line in lines)


def test_new_node_developmental_scaffold_passes_validate(tmp_path) -> None:
    out = tmp_path / "dev.json"

    code = cli_main(
        [
            "new-node",
            "--modality",
            "vision",
            "--id",
            "vision.test.developmental",
            "--out",
            str(out),
            "--developmental",
            "--loop",
            "prediction",
            "--knowledge-domain",
            "vision_world",
        ]
    )

    assert code == 0
    node = json.loads(out.read_text(encoding="utf-8"))
    assert node["category"] == "developmental"
    assert node["loop"] == "prediction"
    assert node["knowledge_domain"] == "vision_world"
    code, lines = validate_node_report(out, check_url=False)
    assert code == 0
    assert any("Developmental discipline valid" in line for line in lines)


def test_doctor_reports_developmental_discipline_check(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    code, lines = doctor_report()

    assert code == 0
    assert any(line.startswith("developmental discipline | OK") for line in lines)
