from __future__ import annotations

from core.trace import EXPERT_EVENT_KINDS, TraceWriter


def emit_checkpoint_metric(
    trace: TraceWriter,
    *,
    stage: str,
    step: int,
    metric: str,
    value: float,
) -> None:
    trace.write_developmental(
        "checkpoint_metric",
        stage=stage,
        step=step,
        metric=metric,
        value=float(value),
    )


def emit_surprise(
    trace: TraceWriter,
    *,
    stage: str,
    step: int,
    sample_id: str,
    surprise_value: float,
) -> None:
    trace.write_developmental(
        "surprise",
        stage=stage,
        step=step,
        sample_id=sample_id,
        surprise_value=float(surprise_value),
    )


def emit_memory_write(
    trace: TraceWriter,
    *,
    stage: str,
    step: int,
    provenance: str,
    content_hash: str,
) -> None:
    trace.write_developmental(
        "memory_write",
        stage=stage,
        step=step,
        provenance=provenance,
        content_hash=content_hash,
    )


def emit_memory_read(
    trace: TraceWriter,
    *,
    stage: str,
    step: int,
    query_hash: str,
    k: int,
    hit_count: int,
) -> None:
    trace.write_developmental(
        "memory_read",
        stage=stage,
        step=step,
        query_hash=query_hash,
        k=int(k),
        hit_count=int(hit_count),
    )


def emit_routing_summary(
    trace: TraceWriter,
    *,
    stage: str,
    step: int,
    experts_active: list[int],
    weights: list[float],
    entropy: float,
) -> None:
    trace.write_developmental(
        "routing_summary",
        stage=stage,
        step=step,
        experts_active=list(experts_active),
        weights=[float(weight) for weight in weights],
        entropy=float(entropy),
    )


def emit_expert_event(
    trace: TraceWriter,
    *,
    stage: str,
    step: int,
    kind: str,
    expert_ids: list[int | str],
) -> None:
    if kind not in EXPERT_EVENT_KINDS:
        raise ValueError(f"expert_event kind must be one of {sorted(EXPERT_EVENT_KINDS)}")
    trace.write_developmental(
        "expert_event",
        stage=stage,
        step=step,
        kind=kind,
        expert_ids=list(expert_ids),
    )


def emit_capability_check(
    trace: TraceWriter,
    *,
    stage: str,
    required: list[str],
    present: list[str],
    missing: list[str],
) -> None:
    trace.write_developmental(
        "capability_check",
        stage=stage,
        required=list(required),
        present=list(present),
        missing=list(missing),
    )


def emit_self_correction(
    trace: TraceWriter,
    *,
    stage: str,
    step: int,
    sample_id: str,
    from_prediction: int | str,
    to_prediction: int | str,
    reason: str,
) -> None:
    trace.write_developmental(
        "self_correction",
        stage=stage,
        step=step,
        sample_id=str(sample_id),
        from_prediction=from_prediction,
        to_prediction=to_prediction,
        reason=str(reason),
    )


def emit_developmental_curve_point(
    trace: TraceWriter,
    *,
    stage: str,
    checkpoint: int,
    metric: str,
    value: float,
    expected_shape: str,
) -> None:
    trace.write_developmental(
        "developmental_curve_point",
        stage=stage,
        checkpoint=int(checkpoint),
        metric=metric,
        value=float(value),
        expected_shape=expected_shape,
    )
