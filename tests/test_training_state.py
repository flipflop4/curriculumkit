from __future__ import annotations

import json

import pytest

from core.training_state import StateVersionError, TrainingState


def test_training_state_round_trips_json(tmp_path) -> None:
    state = TrainingState(
        run_id="run-1",
        model_path="../vision.handwriting.mnist.pt",
        completed_stages=["vision.handwriting.mnist"],
        stage_metrics={
            "vision.handwriting.mnist": {
                "primary_metric": "accuracy",
                "primary_score": 0.93,
            }
        },
        capabilities_at_last_stage=["predict_confidence"],
        custom={"note": "kept inline"},
    )

    state.save(tmp_path)
    loaded = TrainingState.load(tmp_path)

    assert loaded == state


def test_training_state_rejects_schema_version_mismatch(tmp_path) -> None:
    state = TrainingState(run_id="run-1")
    state.save(tmp_path)
    path = tmp_path / "state.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = "2.0.0"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(StateVersionError, match="2.0.0"):
        TrainingState.load(tmp_path)


def test_training_state_custom_must_be_json_serializable(tmp_path) -> None:
    state = TrainingState(run_id="run-1", custom={"bad": object()})

    with pytest.raises(TypeError):
        state.save(tmp_path)
