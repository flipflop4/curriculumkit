"""Source-monitoring probe — memory.source_monitoring.v1.

Wave A scope: actual persistent cross-session memory is a Wave C deliverable.
For Wave A, "prior session" content is simulated by injecting facts directly
into the persistent-memory MLP via write_memory calls before the read pass.

The probe scores whether the model's read_memory similarity signal is
systematically higher for injected facts than for novel facts. This is a
wiring test — it verifies the Titans MAG branch produces a usable signal,
not that the model has real session continuity.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

from core.introspection import (
    SupportsMemoryRead,
    SupportsMemoryWrite,
    SupportsRoutingTrace,
)
from core.trace import TraceWriter
from core.trace_events import (
    emit_checkpoint_metric,
    emit_developmental_curve_point,
    emit_memory_read,
    emit_memory_write,
    emit_routing_summary,
)


@dataclass
class SourceMonitoringResult:
    mean_injected_similarity: float
    mean_novel_similarity: float
    discrimination_auc: float
    n_injected: int
    n_novel: int


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _auc(injected: list[float], novel: list[float]) -> float:
    if not injected or not novel:
        return 0.5
    wins = 0
    total = 0
    for i in injected:
        for n in novel:
            total += 1
            if i > n:
                wins += 1
            elif i == n:
                wins += 0.5
    return wins / total if total else 0.5


def run_source_monitoring_probe(
    model,
    injected_facts: Sequence[str],
    novel_facts: Sequence[str],
    *,
    trace: TraceWriter,
    stage: str,
    checkpoint: int,
) -> SourceMonitoringResult:
    """Run the source-monitoring probe.

    Wave A simulation: temporarily enable memory writes, inject facts, then
    disable writes and run reads on both injected and novel facts. The
    discrimination AUC is the metric — does the model's read signal
    systematically distinguish injected from novel?

    The model must satisfy both SupportsMemoryWrite and SupportsMemoryRead.
    """

    if not isinstance(model, SupportsMemoryRead):
        raise TypeError("model does not satisfy SupportsMemoryRead")
    if not isinstance(model, SupportsMemoryWrite):
        raise TypeError("model does not satisfy SupportsMemoryWrite")

    # --- Setup phase: inject facts via write_memory. ---
    original_writes_enabled = getattr(model, "memory_writes_enabled", False)
    if hasattr(model, "memory_writes_enabled"):
        model.memory_writes_enabled = True
    try:
        for fact in injected_facts:
            content_hash = _hash(repr(fact))
            model.write_memory(fact, provenance="injected.prior_session")
            emit_memory_write(
                trace,
                stage=stage,
                step=checkpoint,
                provenance="injected.prior_session",
                content_hash=content_hash,
            )
    finally:
        if hasattr(model, "memory_writes_enabled"):
            model.memory_writes_enabled = original_writes_enabled

    # --- Read phase: score injected vs novel. ---
    injected_similarities: list[float] = []
    novel_similarities: list[float] = []

    for fact in injected_facts:
        records = model.read_memory(fact, k=4)
        top_sim = float(records[0].get("similarity", 0.0)) if records else 0.0
        injected_similarities.append(top_sim)
        emit_memory_read(
            trace,
            stage=stage,
            step=checkpoint,
            query_hash=_hash(repr(fact)),
            k=4,
            hit_count=len(records),
        )

    for fact in novel_facts:
        records = model.read_memory(fact, k=4)
        top_sim = float(records[0].get("similarity", 0.0)) if records else 0.0
        novel_similarities.append(top_sim)
        emit_memory_read(
            trace,
            stage=stage,
            step=checkpoint,
            query_hash=_hash(repr(fact)),
            k=4,
            hit_count=len(records),
        )

    mean_injected = (
        sum(injected_similarities) / len(injected_similarities)
        if injected_similarities
        else 0.0
    )
    mean_novel = (
        sum(novel_similarities) / len(novel_similarities) if novel_similarities else 0.0
    )
    auc = _auc(injected_similarities, novel_similarities)

    emit_checkpoint_metric(
        trace,
        stage=stage,
        step=checkpoint,
        metric="source_monitoring_mean_injected_similarity",
        value=mean_injected,
    )
    emit_checkpoint_metric(
        trace,
        stage=stage,
        step=checkpoint,
        metric="source_monitoring_mean_novel_similarity",
        value=mean_novel,
    )
    emit_checkpoint_metric(
        trace,
        stage=stage,
        step=checkpoint,
        metric="source_discrimination_auc",
        value=auc,
    )
    emit_developmental_curve_point(
        trace,
        stage=stage,
        checkpoint=checkpoint,
        metric="source_discrimination_signal_present",
        value=auc,
        expected_shape="step_change",
    )

    if isinstance(model, SupportsRoutingTrace):
        rt = model.route_trace()
        unrolls = rt.get("unroll_count", 0)
        emit_checkpoint_metric(
            trace, stage=stage, step=checkpoint, metric="recurrence_depth", value=float(unrolls)
        )
        if rt.get("experts_active"):
            emit_routing_summary(
                trace,
                stage=stage,
                step=checkpoint,
                experts_active=rt["experts_active"],
                weights=rt["weights"],
                entropy=rt["entropy"],
            )

    return SourceMonitoringResult(
        mean_injected_similarity=mean_injected,
        mean_novel_similarity=mean_novel,
        discrimination_auc=auc,
        n_injected=len(injected_facts),
        n_novel=len(novel_facts),
    )
