from __future__ import annotations

import math

import torch
import torch.nn as nn

import curriculumkit
import core.engine as engine_module
from core.node_loader import load_node


class HeterogeneousCurriculumModel(nn.Module):
    def __init__(self, hidden_dim: int = 12):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.adapters = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        self.bound_stage_ids: list[str] = []

    def bind_stage(self, node_spec: dict) -> curriculumkit.StageBinding:
        stage_id = node_spec["id"]
        key = _safe_key(stage_id)
        input_dim = math.prod(node_spec["input_schema"]["shape"])
        num_classes = int(node_spec["target_schema"]["classes"])
        if key not in self.adapters:
            self.adapters[key] = nn.Sequential(
                nn.Linear(input_dim, self.hidden_dim),
                nn.ReLU(),
            )
            self.heads[key] = nn.Linear(self.hidden_dim, num_classes)
        self.bound_stage_ids.append(stage_id)

        def prepare_batch(batch: dict, device) -> dict:
            observation = batch["observation"].to(device).float()
            return {
                "observation": observation.reshape(observation.shape[0], -1),
                "target": batch["target"].to(device).long(),
                "metadata": batch.get("metadata"),
            }

        def forward(model, batch: dict):
            features = model.adapters[key](batch["observation"])
            return model.heads[key](features)

        return curriculumkit.StageBinding(
            module=self,
            prepare_batch=prepare_batch,
            forward=forward,
            optimizer_parameters=self.parameters,
        )


def test_default_engine_runs_heterogeneous_nodes_with_stage_binding(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    def small_load_node(stage_id: str) -> dict:
        node = load_node(stage_id)
        if node["id"] in {
            "quantity.compare_counts.v1",
            "resource.minimum_evidence.v1",
        }:
            node = dict(node)
            gen = dict(node.get("generator") or {})
            gen["train_size"] = 32
            gen["val_size"] = 16
            gen["test_size"] = 16
            node["generator"] = gen
        return node

    monkeypatch.setattr(engine_module, "load_node", small_load_node)
    model = HeterogeneousCurriculumModel()

    results = curriculumkit.run(
        [
            "quantity.compare_counts.v1",
            "resource.minimum_evidence.v1",
        ],
        model=model,
        max_epochs=1,
        batch_size=8,
        device="cpu",
        save_checkpoints=False,
        trace_dir=False,
    )

    assert [result.node_id for result in results] == [
        "quantity.compare_counts.v1",
        "resource.minimum_evidence.v1",
    ]
    assert set(model.adapters) == {
        _safe_key("quantity.compare_counts.v1"),
        _safe_key("resource.minimum_evidence.v1"),
    }
    assert model.heads[_safe_key("quantity.compare_counts.v1")].out_features == 3
    assert model.heads[_safe_key("resource.minimum_evidence.v1")].out_features == 16


def test_stage_binding_predict_hook_is_used_by_evaluator() -> None:
    from core.evaluation import Evaluator
    from torch.utils.data import DataLoader, Dataset

    class ToyDataset(Dataset):
        def __len__(self) -> int:
            return 4

        def __getitem__(self, index: int) -> dict:
            return {
                "observation": torch.ones(2),
                "target": torch.tensor(1),
                "metadata": {"index": index},
            }

    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(1))

        def forward(self, observation):
            return torch.zeros(observation.shape[0], 2)

    def predict(output, batch):
        return torch.ones(output.shape[0], dtype=torch.long)

    binding = curriculumkit.StageBinding(predict=predict)
    spec = {
        "id": "test.binding",
        "version": "0.0.0",
        "evaluation": {"metric": "accuracy", "threshold": 1.0},
    }
    result = Evaluator(spec, binding=binding).evaluate(
        ToyModel(),
        DataLoader(ToyDataset(), batch_size=4),
    )
    assert result.primary_score == 1.0


def _safe_key(stage_id: str) -> str:
    return stage_id.replace(".", "__")
