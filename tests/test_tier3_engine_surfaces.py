from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset

from core.evaluation import Evaluator, register_metric


class TinyDataset(Dataset):
    def __init__(self, observations: torch.Tensor, targets: torch.Tensor):
        self.observations = observations
        self.targets = targets

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(self, index: int) -> dict:
        return {
            "observation": self.observations[index],
            "target": self.targets[index],
            "metadata": {
                "index": index,
                "sample_id": str(index),
                "earliest_step": 2,
                "max_steps": 4,
                "required_budget": 0,
                "num_budget_options": 3,
            },
        }


class LinearHead(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)
        with torch.no_grad():
            self.linear.weight.zero_()
            self.linear.bias.zero_()
            self.linear.bias[1] = 4.0

    def forward(self, x):
        if x.ndim > 2:
            x = x.reshape(x.shape[0], -1)
        return self.linear(x)


def _spec(metric: str) -> dict:
    return {
        "id": "test.node",
        "version": "0.0.0",
        "evaluation": {"metric": metric, "threshold": 0.5},
    }


def test_evaluator_passes_raw_outputs_to_metric() -> None:
    seen: dict[str, object] = {}

    def raw_metric(predictions, targets, raw_outputs=None):
        seen["predictions"] = predictions
        seen["raw_outputs"] = raw_outputs
        return 1.0

    register_metric("test_raw_outputs_metric", raw_metric)
    loader = DataLoader(
        TinyDataset(torch.ones(3, 5), torch.ones(3, dtype=torch.long)),
        batch_size=3,
    )
    Evaluator(_spec("test_raw_outputs_metric")).evaluate(LinearHead(5, 2), loader)
    assert seen["predictions"] == [1, 1, 1]
    assert len(seen["raw_outputs"]) == 3
    assert len(seen["raw_outputs"][0]) == 2


def test_budget_request_metric_receives_confidence_channel() -> None:
    class ConfidentModel(LinearHead):
        def predict_confidence(self, observation):
            return torch.ones(observation.shape[0])

    loader = DataLoader(
        TinyDataset(torch.ones(4, 5), torch.ones(4, dtype=torch.long)),
        batch_size=4,
    )
    result = Evaluator(_spec("budget_request_score")).evaluate(
        ConfidentModel(5, 2),
        loader,
    )
    assert result.primary_score == 1.0


def test_early_exit_metric_uses_stream_prefix() -> None:
    class StreamingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))

        def forward(self, x):
            return torch.zeros(x.shape[0], 2)

        def stream_prefix(self, prefix):
            logits = torch.zeros(prefix.shape[0], 2)
            logits[:, 1] = 5.0
            stop = torch.full((prefix.shape[0],), prefix.shape[1] >= 2)
            return logits, stop

    loader = DataLoader(
        TinyDataset(torch.ones(3, 4, 2), torch.ones(3, dtype=torch.long)),
        batch_size=3,
    )
    result = Evaluator(_spec("early_exit_score")).evaluate(StreamingModel(), loader)
    assert result.primary_score == 1.0


def test_pre_registration_metric_uses_commit_phase() -> None:
    class PreRegisteringModel(LinearHead):
        def pre_register(self, commit_observation):
            logits = torch.zeros(commit_observation.shape[0], 2)
            logits[:, 1] = 5.0
            return logits

    loader = DataLoader(
        TinyDataset(torch.ones(4, 2, 4), torch.ones(4, dtype=torch.long)),
        batch_size=4,
    )
    result = Evaluator(_spec("pre_registration_score")).evaluate(
        PreRegisteringModel(8, 2),
        loader,
    )
    assert result.primary_score == 1.0


def test_self_correction_metric_receives_model_trace() -> None:
    class CorrectingModel(LinearHead):
        def self_correction_trace(self):
            return [
                {
                    "sample_id": str(i),
                    "from_prediction": 0,
                    "to_prediction": 1,
                    "corrected": True,
                }
                for i in range(4)
            ]

    loader = DataLoader(
        TinyDataset(torch.ones(4, 5), torch.ones(4, dtype=torch.long)),
        batch_size=4,
    )
    result = Evaluator(_spec("self_correction_score")).evaluate(
        CorrectingModel(5, 2),
        loader,
    )
    assert result.primary_score == 1.0
