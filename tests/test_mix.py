from __future__ import annotations

import copy
import importlib
import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import Dataset

import curriculumkit as curriculum
from core.engine import CurriculumEngine
from core.exceptions import CurriculumConfigError
from core.mix import MixDataset, MixNode, mix


ROOT = Path(__file__).resolve().parents[1]


class SourceDataset(Dataset):
    def __init__(self, node_id: str, size: int):
        self.node_id = node_id
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> dict:
        return {
            "observation": torch.ones(784),
            "target": torch.tensor(0, dtype=torch.long),
            "metadata": {"node_id": self.node_id, "index": index},
        }


class FakeAdapter:
    def __init__(self, node_spec: dict):
        self.node_spec = node_spec

    def get_dataset(self, split: str):
        return SourceDataset(self.node_spec["id"], 2)

    def get_dataloader(self, split: str, batch_size: int = 32, shuffle: bool = True):
        from torch.utils.data import DataLoader

        return DataLoader(self.get_dataset(split), batch_size=batch_size)


class SimpleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(784, 10)
        with torch.no_grad():
            self.linear.weight.zero_()
            self.linear.bias.zero_()
            self.linear.bias[0] = 1.0

    def forward(self, x):
        return self.linear(x)


@pytest.fixture()
def mnist_spec() -> dict:
    with (ROOT / "nodes" / "vision" / "handwriting.mnist.json").open(
        "r", encoding="utf-8"
    ) as handle:
        return json.load(handle)


@pytest.fixture()
def fashion_spec() -> dict:
    with (ROOT / "nodes" / "vision" / "handwriting.fashion.json").open(
        "r", encoding="utf-8"
    ) as handle:
        return json.load(handle)


def test_mix_returns_mixnode_with_mix_id() -> None:
    node = curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion")

    assert isinstance(node, MixNode)
    assert node.mix_id.startswith("mix.")


def test_mix_id_is_order_independent() -> None:
    first = curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion")
    second = curriculum.mix("vision.handwriting.fashion", "vision.handwriting.mnist")

    assert first.mix_id == second.mix_id


def test_mix_requires_two_sources() -> None:
    with pytest.raises(CurriculumConfigError, match="at least two"):
        curriculum.mix("vision.handwriting.mnist")


def test_mixdataset_len_equals_sum_of_source_lengths() -> None:
    dataset = MixDataset([SourceDataset("a", 2), SourceDataset("b", 3)])

    assert len(dataset) == 5


def test_mixdataset_getitem_returns_sample_dict() -> None:
    dataset = MixDataset([SourceDataset("a", 1), SourceDataset("b", 1)])

    sample = dataset[0]

    assert set(sample) >= {"observation", "target", "metadata"}


def test_mixdataset_index_mapping_is_deterministic() -> None:
    dataset = MixDataset([SourceDataset("source_a", 2), SourceDataset("source_b", 2)])

    first = dataset[0]["metadata"]["source_node_id"]
    second = dataset[2]["metadata"]["source_node_id"]
    assert dataset[0]["metadata"]["source_node_id"] == first
    assert dataset[2]["metadata"]["source_node_id"] == second


def test_mixing_different_input_shape_raises(mnist_spec: dict, fashion_spec: dict, monkeypatch) -> None:
    bad = copy.deepcopy(fashion_spec)
    bad["input_schema"]["shape"] = [1, 32, 32]
    mix_module = importlib.import_module("core.mix")

    monkeypatch.setattr(mix_module, "load_node", lambda stage_id: mnist_spec if stage_id == "a" else bad)

    with pytest.raises(CurriculumConfigError, match="input_schema.shape"):
        mix("a", "b")


def test_mixing_different_target_classes_raises(mnist_spec: dict, fashion_spec: dict, monkeypatch) -> None:
    bad = copy.deepcopy(fashion_spec)
    bad["target_schema"]["classes"] = 100
    mix_module = importlib.import_module("core.mix")

    monkeypatch.setattr(mix_module, "load_node", lambda stage_id: mnist_spec if stage_id == "a" else bad)

    with pytest.raises(CurriculumConfigError, match="target_schema.classes"):
        mix("a", "b")


def test_sample_metadata_includes_source_node_id() -> None:
    dataset = MixDataset([SourceDataset("source_a", 1), SourceDataset("source_b", 1)])

    assert dataset[1]["metadata"]["source_node_id"] in {"source_a", "source_b"}


def test_mix_accepts_and_normalises_weights() -> None:
    node = curriculum.mix(
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
        weights=[7, 3],
    )

    assert node.sampling_weights == [0.7, 0.3]


def test_mix_rejects_wrong_weight_count() -> None:
    with pytest.raises(CurriculumConfigError, match="weights"):
        curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion", weights=[1, 2, 3])


def test_mix_threshold_max_and_literal() -> None:
    max_node = curriculum.mix(
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
        threshold="max",
    )
    literal_node = curriculum.mix(
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
        threshold=0.7,
    )

    assert max_node.to_node_spec()["evaluation"]["threshold"] == 0.92
    assert literal_node.to_node_spec()["evaluation"]["threshold"] == 0.7


def test_weighted_mixdataset_distribution_is_observable() -> None:
    dataset = MixDataset(
        [SourceDataset("source_a", 100), SourceDataset("source_b", 100)],
        weights=[0.9, 0.1],
    )

    counts = {"source_a": 0, "source_b": 0}
    for index in range(200):
        counts[dataset[index]["metadata"]["source_node_id"]] += 1

    assert counts["source_a"] > counts["source_b"] * 4


def test_mixnode_propagates_shared_category_and_phase() -> None:
    node = curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion")
    spec = node.to_node_spec()

    assert spec["category"] == "perceptual"
    assert spec["phase"] == 1


def test_mixnode_omits_category_when_sources_disagree(
    mnist_spec: dict, fashion_spec: dict, monkeypatch
) -> None:
    diverged = copy.deepcopy(fashion_spec)
    diverged["category"] = "cognitive"
    mix_module = importlib.import_module("core.mix")

    monkeypatch.setattr(
        mix_module,
        "load_node",
        lambda stage_id: mnist_spec if stage_id == "a" else diverged,
    )

    node = mix("a", "b")
    spec = node.to_node_spec()

    assert "category" not in spec
    # phase still matches since both share it
    assert spec["phase"] == 1


def test_mixnode_omits_taxonomy_when_one_source_lacks_it(
    mnist_spec: dict, fashion_spec: dict, monkeypatch
) -> None:
    missing = copy.deepcopy(fashion_spec)
    missing.pop("category", None)
    missing.pop("phase", None)
    mix_module = importlib.import_module("core.mix")

    monkeypatch.setattr(
        mix_module,
        "load_node",
        lambda stage_id: mnist_spec if stage_id == "a" else missing,
    )

    node = mix("a", "b")
    spec = node.to_node_spec()

    assert "category" not in spec
    assert "phase" not in spec


def test_mixnode_propagates_shared_pressures(
    mnist_spec: dict, fashion_spec: dict, monkeypatch
) -> None:
    a = copy.deepcopy(mnist_spec)
    b = copy.deepcopy(fashion_spec)
    a["pressures"] = ["interference", "compression"]
    b["pressures"] = ["compression", "interference"]
    mix_module = importlib.import_module("core.mix")

    monkeypatch.setattr(
        mix_module,
        "load_node",
        lambda stage_id: a if stage_id == "a" else b,
    )

    node = mix("a", "b")
    spec = node.to_node_spec()

    assert sorted(spec["pressures"]) == ["compression", "interference"]


def test_mixnode_stage_is_handled_by_engine(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    node = curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion")
    engine = CurriculumEngine()
    monkeypatch.setattr(
        engine,
        "_get_adapter",
        lambda node_spec, **kwargs: FakeAdapter(node_spec),
    )

    def trainer(model, dataloader, epoch: int) -> float:
        return 0.1

    results = engine.run([node], model=SimpleModel(), max_epochs=1, trainer=trainer)

    assert results[0].node_id == node.mix_id
    assert results[0].threshold_met is True
