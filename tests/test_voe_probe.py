"""Phase 1 verification for the VoE probe."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from core.trace import TraceWriter
from models import ModelScale, WaveAConfig, WaveAModel
from models.lewm import LeWM, LeWMConfig, train_lewm
from probes.synthetic_physics import make_dataset
from probes.voe import run_voe_probe
from sdk.validate_node import validate_node


def _tiny_model() -> WaveAModel:
    cfg = WaveAConfig.from_scale(ModelScale.TINY)
    cfg.max_patches = 64
    cfg.loop_blocks = 1
    cfg.prelude_layers = 1
    cfg.coda_layers = 1
    cfg.train_unrolls = 1
    return WaveAModel(cfg)


def test_synthetic_physics_dataset_shape() -> None:
    possible, impossible = make_dataset(n_possible=4, n_impossible=4)
    assert possible.shape == (4, 8, 1, 16, 16)
    assert impossible.shape == (4, 8, 1, 16, 16)
    assert possible.dtype == torch.float32


def test_lewm_trains_briefly_and_can_be_frozen() -> None:
    torch.manual_seed(0)
    lewm = LeWM(LeWMConfig(frame_size=16, latent_dim=16, encoder_channels=8))
    possible, _ = make_dataset(n_possible=4, n_impossible=4)
    history = train_lewm(lewm, possible, steps=10, batch_size=2)
    assert len(history) == 10
    assert all(loss == loss for loss in history)  # no NaNs
    lewm.freeze()
    for param in lewm.parameters():
        assert not param.requires_grad


def test_voe_probe_runs_end_to_end(tmp_path) -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    lewm = LeWM(LeWMConfig(frame_size=16, latent_dim=16, encoder_channels=8))
    possible, impossible = make_dataset(n_possible=3, n_impossible=3)
    train_lewm(lewm, possible, steps=10, batch_size=2)
    lewm.freeze()

    trace_path = tmp_path / "trace.jsonl"
    trace = TraceWriter(trace_path, run_id="voe-test")

    result = run_voe_probe(
        model,
        lewm,
        possible,
        impossible,
        trace=trace,
        stage="probe.voe",
        checkpoint=0,
    )
    trace.close()

    assert result.n_pairs == 3
    assert result.mean_possible_surprise == result.mean_possible_surprise  # finite

    lines = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
    types = [row.get("type") for row in lines]
    assert types.count("surprise") == 6  # 3 possible + 3 impossible
    assert "developmental_curve_point" in types
    curve = next(row for row in lines if row.get("type") == "developmental_curve_point")
    assert curve["metric"] == "voe_separation"
    assert curve["expected_shape"] == "monotonic_rise"


def test_voe_node_validates_against_schema() -> None:
    node_path = Path(__file__).resolve().parents[1] / "nodes" / "world" / "violation_expectation.v1.json"
    node = validate_node(node_path)
    assert node["category"] == "developmental"
    assert node["loop"] == "prediction"
    assert "estimate_surprise" in node["introspection_required"]
