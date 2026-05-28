"""Calibration probe — self.calibration.batch_accuracy_prediction.v1.

Scores Expected Calibration Error (ECE) by binning (predicted_confidence,
observed_correctness) pairs into 10 buckets.

The model's predict_confidence is per-batch — for Wave A we treat all
samples in a batch as sharing the batch confidence. Phase 2 may add a
per-sample confidence head.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from core.introspection import SupportsConfidence, SupportsRoutingTrace
from core.trace import TraceWriter
from core.trace_events import (
    emit_checkpoint_metric,
    emit_developmental_curve_point,
    emit_routing_summary,
)


@dataclass
class CalibrationResult:
    ece: float
    mean_confidence: float
    mean_correctness: float
    n_samples: int


def expected_calibration_error(
    confidences: torch.Tensor,
    correctness: torch.Tensor,
    n_buckets: int = 10,
) -> float:
    """Compute ECE: sum_b (|B_b|/N) * |conf(B_b) - acc(B_b)|.

    Both inputs shape (N,), confidences in [0, 1], correctness in {0, 1}.
    """

    if confidences.numel() == 0:
        return 0.0
    n = confidences.numel()
    bucket_edges = torch.linspace(0.0, 1.0, n_buckets + 1)
    ece = 0.0
    for b in range(n_buckets):
        lo = bucket_edges[b].item()
        hi = bucket_edges[b + 1].item()
        if b == n_buckets - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if mask.sum().item() == 0:
            continue
        conf_b = confidences[mask].mean().item()
        acc_b = correctness[mask].float().mean().item()
        weight = mask.sum().item() / n
        ece += weight * abs(conf_b - acc_b)
    return ece


def run_calibration_probe(
    model,
    samples: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    trace: TraceWriter,
    stage: str,
    checkpoint: int,
    expected_shape: str = "monotonic_rise",
) -> CalibrationResult:
    """Run the calibration probe.

    Args:
        model: a model that satisfies SupportsConfidence.
        samples: iterable of (byte_ids_batch, correctness_batch) pairs.
            byte_ids_batch shape (B, S); correctness_batch shape (B,) with
            values in {0, 1} as the harness-logged actual.
        trace: an open TraceWriter to emit events into.
        stage: stage identifier.
        checkpoint: checkpoint step.
        expected_shape: expected_curve.shape value from the node spec.

    Returns:
        A CalibrationResult with the aggregate metrics.
    """

    if not isinstance(model, SupportsConfidence):
        raise TypeError("model does not satisfy SupportsConfidence")

    all_confidences = []
    all_correctness = []
    step = checkpoint
    for byte_ids, correct in samples:
        confidence = model.predict_confidence(byte_ids)
        if confidence.dim() == 0:
            confidence = confidence.unsqueeze(0)
        if confidence.numel() == 1 and correct.numel() > 1:
            confidence = confidence.expand(correct.numel())
        all_confidences.append(confidence.detach().cpu().float())
        all_correctness.append(correct.detach().cpu().float())

    confidences = torch.cat(all_confidences)
    correctness = torch.cat(all_correctness)

    ece = expected_calibration_error(confidences, correctness)
    result = CalibrationResult(
        ece=ece,
        mean_confidence=float(confidences.mean().item()),
        mean_correctness=float(correctness.mean().item()),
        n_samples=int(confidences.numel()),
    )

    emit_checkpoint_metric(trace, stage=stage, step=step, metric="ece", value=ece)
    emit_checkpoint_metric(
        trace, stage=stage, step=step, metric="mean_confidence", value=result.mean_confidence
    )
    emit_checkpoint_metric(
        trace, stage=stage, step=step, metric="mean_correctness", value=result.mean_correctness
    )
    if isinstance(model, SupportsRoutingTrace):
        rt = model.route_trace()
        unrolls = rt.get("unroll_count", 0)
        emit_checkpoint_metric(
            trace, stage=stage, step=step, metric="recurrence_depth", value=float(unrolls)
        )
        if rt.get("experts_active"):
            emit_routing_summary(
                trace,
                stage=stage,
                step=step,
                experts_active=rt["experts_active"],
                weights=rt["weights"],
                entropy=rt["entropy"],
            )
    emit_developmental_curve_point(
        trace,
        stage=stage,
        checkpoint=checkpoint,
        metric="calibration_quality",
        value=1.0 - ece,
        expected_shape=expected_shape,
    )
    return result
