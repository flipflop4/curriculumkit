from __future__ import annotations

import pytest

from core.callback import _build_metrics_dict, call_stage_callback, validate_callback
from core.evaluation import EvaluationResult
from core.exceptions import CallbackError


class Model:
    def __init__(self):
        self.modified = False


@pytest.fixture()
def eval_result() -> EvaluationResult:
    return EvaluationResult(
        node_id="vision.handwriting.mnist",
        node_version="1.0.0",
        split="val",
        primary_metric="accuracy",
        primary_score=0.93,
        threshold=0.92,
        threshold_met=True,
        competencies={},
        raw_predictions=None,
        num_samples=100,
        evaluation_seconds=0.01,
    )


def test_none_callback_returns_original_model(eval_result: EvaluationResult) -> None:
    model = Model()

    assert call_stage_callback(None, model, "vision.handwriting.mnist", eval_result) is model


def test_callback_returning_model_directly_is_carried_forward(eval_result: EvaluationResult) -> None:
    model = Model()
    replacement = Model()

    def callback(model, stage, metrics):
        return replacement

    assert call_stage_callback(callback, model, "vision.handwriting.mnist", eval_result) is replacement


def test_callback_returning_state_dict_extracts_model(eval_result: EvaluationResult) -> None:
    model = Model()
    modified_model = Model()
    optimizer = object()

    def callback(model, stage, metrics):
        return {"model": modified_model, "optimizer": optimizer}

    assert call_stage_callback(callback, model, "vision.handwriting.mnist", eval_result) is modified_model


def test_callback_returning_none_raises_callback_error(eval_result: EvaluationResult) -> None:
    def callback(model, stage, metrics):
        return None

    with pytest.raises(CallbackError, match="returned None"):
        call_stage_callback(callback, Model(), "vision.handwriting.mnist", eval_result)


def test_callback_returning_dict_without_model_raises(eval_result: EvaluationResult) -> None:
    def callback(model, stage, metrics):
        return {}

    with pytest.raises(CallbackError, match="without a 'model' key"):
        call_stage_callback(callback, Model(), "vision.handwriting.mnist", eval_result)


def test_build_metrics_dict_contains_required_keys(eval_result: EvaluationResult) -> None:
    assert set(_build_metrics_dict(eval_result)) == {
        "primary_metric",
        "primary_score",
        "threshold",
        "threshold_met",
        "competencies",
        "num_samples",
        "evaluation_seconds",
    }


def test_validate_callback_rejects_too_few_parameters() -> None:
    def callback(model, stage):
        return model

    with pytest.raises(CallbackError, match="must accept 3 arguments"):
        validate_callback(callback)


def test_validate_callback_none_does_not_raise() -> None:
    validate_callback(None)


def test_callback_can_modify_model_in_place(eval_result: EvaluationResult) -> None:
    model = Model()

    def callback(model, stage, metrics):
        model.modified = True
        return model

    result = call_stage_callback(callback, model, "vision.handwriting.mnist", eval_result)

    assert result is model
    assert model.modified is True


def test_callback_receives_correct_stage_string(eval_result: EvaluationResult) -> None:
    seen = {}

    def callback(model, stage, metrics):
        seen["stage"] = stage
        return model

    call_stage_callback(callback, Model(), "vision.handwriting.mnist", eval_result)

    assert seen["stage"] == "vision.handwriting.mnist"
