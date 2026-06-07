from __future__ import annotations

import torch
import pytest

import curriculumkit as curriculum
from components.routers import TopKRouter
from components.stage_models import (
    DenseSharedTrunk,
    PrivateStageColumns,
    ProgressiveColumns,
    RoutedMoEStageModel,
)
from components.transfer import TransferRow, summarize_transfer, transfer_delta


def _node(node_id: str, shape: list[int], classes: int) -> dict:
    return {
        "id": node_id,
        "version": "1.0.0",
        "input_schema": {"shape": shape, "dtype": "float32", "range": [0, 1]},
        "target_schema": {"classes": classes},
    }


def _batch(batch_size: int = 4, in_features: int = 8, classes: int = 3) -> dict:
    return {
        "observation": torch.randn(batch_size, in_features),
        "target": torch.randint(0, classes, (batch_size,)),
    }


def test_topk_router_returns_features_and_stats() -> None:
    router = TopKRouter(hidden_dim=8, num_experts=4, top_k=2, num_shared_experts=1)
    output = router(torch.randn(5, 8))
    assert output.shape == (5, 8)
    assert router.balance_loss().ndim == 0
    stats = router.stats()
    assert stats.total_hits == 10
    assert 0.0 <= stats.entropy <= 1.0
    assert 0.0 <= stats.max_share <= 1.0
    assert len(stats.shares) == 4


def test_dense_shared_trunk_stage_binding_outputs_target_classes() -> None:
    model = DenseSharedTrunk(hidden_dim=16)
    binding = model.bind_stage(_node("quantity.test_dense.v1", [8], 3))
    prepared = binding.prepare_batch(_batch(classes=3), device=torch.device("cpu"))
    output = binding.forward(model, prepared)
    assert output.shape == (4, 3)


def test_private_stage_columns_keep_separate_heads() -> None:
    model = PrivateStageColumns(hidden_dim=16)
    first = model.bind_stage(_node("quantity.private_a.v1", [8], 3))
    second = model.bind_stage(_node("quantity.private_b.v1", [8], 5))
    assert isinstance(first, curriculum.StageBinding)
    assert isinstance(second, curriculum.StageBinding)
    assert set(model.heads) == {"quantity__private_a__v1", "quantity__private_b__v1"}


def test_progressive_columns_add_lateral_for_compatible_prior() -> None:
    model = ProgressiveColumns(hidden_dim=16)
    model.bind_stage(_node("quantity.progressive_a.v1", [8], 3))
    model.bind_stage(_node("quantity.progressive_b.v1", [8], 5))
    assert "quantity__progressive_b__v1__from__quantity__progressive_a__v1" in model.laterals


def test_routed_moe_stage_model_reports_router_stats() -> None:
    model = RoutedMoEStageModel(hidden_dim=16, num_experts=4, top_k=2)
    binding = model.bind_stage(_node("quantity.routed.v1", [8], 3))
    prepared = binding.prepare_batch(_batch(classes=3), device=torch.device("cpu"))
    output = binding.forward(model, prepared)
    loss = binding.loss_fn(output, prepared["target"], prepared)
    assert output.shape == (4, 3)
    assert loss.ndim == 0
    stats = model.aggregate_router_stats()
    assert stats.total_hits == 8
    assert 0.0 <= stats.entropy <= 1.0


def test_transfer_summary_and_delta() -> None:
    rows = [
        TransferRow(condition="cold", seed=0, score=0.4),
        TransferRow(condition="cold", seed=1, score=0.6, threshold_met=True),
        TransferRow(condition="near", seed=0, score=0.3),
        TransferRow(condition="near", seed=1, score=0.5),
    ]
    summary = summarize_transfer(rows)
    assert summary["cold"]["score_mean"] == 0.5
    assert summary["cold"]["threshold_rate"] == 0.5
    assert transfer_delta(summary, "near") == pytest.approx(-0.1)
