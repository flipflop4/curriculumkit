# pip install -e . torch
# python examples/heterogeneous_stage_binding.py
#
# Demonstrates a heterogeneous curriculum: one model trains across nodes with
# different observation shapes and different target-class counts by exposing
# bind_stage(node_spec). The example uses only procedural synthetic nodes, so
# it does not download datasets.

from __future__ import annotations

import math

import torch.nn as nn

import curriculumkit as curriculum


class MultiStageModel(nn.Module):
    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.adapters = nn.ModuleDict()
        self.heads = nn.ModuleDict()

    def bind_stage(self, node_spec: dict) -> curriculum.StageBinding:
        key = node_spec["id"].replace(".", "__")
        input_dim = math.prod(node_spec["input_schema"]["shape"])
        num_classes = int(node_spec["target_schema"]["classes"])

        if key not in self.adapters:
            self.adapters[key] = nn.Sequential(
                nn.Linear(input_dim, self.hidden_dim),
                nn.ReLU(),
            )
            self.heads[key] = nn.Linear(self.hidden_dim, num_classes)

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

        return curriculum.StageBinding(
            module=self,
            prepare_batch=prepare_batch,
            forward=forward,
            optimizer_parameters=self.parameters,
        )


if __name__ == "__main__":
    model = MultiStageModel()

    results = curriculum.run(
        [
            "quantity.compare_counts.v1",      # input [2, 16], 3 classes
            "resource.minimum_evidence.v1",   # input [16], 16 classes
            "temporal.boundary_detection.v1", # input [2, 32], 32 classes
        ],
        model=model,
        max_epochs=1,
        batch_size=64,
        device="cpu",
        save_checkpoints=False,
        checkpoint_dir="/tmp/curriculumkit-heterogeneous-example",
    )

    print("\n--- Heterogeneous run complete ---")
    for result in results:
        metric = result.evaluation.primary_metric
        score = result.evaluation.primary_score
        print(f"{result.node_id:38s} {metric}={score:.4f}")
