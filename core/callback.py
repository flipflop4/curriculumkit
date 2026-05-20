from __future__ import annotations

from core.evaluation import EvaluationResult
from core.exceptions import CallbackError


def call_stage_callback(
    callback,
    model,
    stage_id: str,
    eval_result: EvaluationResult,
) -> object:
    """
    Call the user's on_stage_complete callback.

    Contract:
        def my_callback(model, stage: str, metrics: dict):
            return model

    The callback receives the trained model, the completed stage node ID, and a
    metrics dict containing primary_metric, primary_score, threshold,
    threshold_met, competencies, num_samples, and evaluation_seconds.

    It may return the model directly, or return a dict containing a "model" key
    for forward-compatibility with a future training state API.
    """
    if callback is None:
        return model

    result = callback(model, stage_id, _build_metrics_dict(eval_result))
    return _extract_model(result, model)


def _build_metrics_dict(eval_result: EvaluationResult) -> dict:
    return {
        "primary_metric": eval_result.primary_metric,
        "primary_score": eval_result.primary_score,
        "threshold": eval_result.threshold,
        "threshold_met": eval_result.threshold_met,
        "competencies": eval_result.competencies,
        "num_samples": eval_result.num_samples,
        "evaluation_seconds": eval_result.evaluation_seconds,
    }


def _extract_model(result, original_model):
    if result is None:
        raise CallbackError(
            "Callback returned None. Return the model "
            "(or a state dict containing 'model')."
        )
    if isinstance(result, dict):
        if "model" not in result:
            raise CallbackError("Callback returned a dict without a 'model' key.")
        return result["model"]
    return result


def validate_callback(callback) -> None:
    """Inspect the callback signature. Raise CallbackError if incompatible."""
    import inspect

    if callback is None:
        return
    sig = inspect.signature(callback)
    params = list(sig.parameters.keys())
    if len(params) < 3:
        raise CallbackError(
            "on_stage_complete must accept 3 arguments: "
            f"(model, stage, metrics). Got: {params}"
        )
