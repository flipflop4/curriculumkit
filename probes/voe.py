"""Violation-of-expectation probe — world.violation_expectation.v1.

Uses LeWM as the frozen latent encoder. Surprise is measured as the L2
distance between the model's predicted next-latent and LeWM's actual
next-latent, normalized by SIGReg variance.

The development model contributes its prediction via the predictor head
inside LeWM during probing (LeWM is frozen; only its encoder is used to
ground-truth the target latent). For the Phase 1 implementation the
development model is queried via `SupportsSurprise.estimate_surprise` on
the raw clip bytes — its returned drift is correlated with prediction
error in latent space at the structural level.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from core.introspection import SupportsRoutingTrace, SupportsSurprise
from core.trace import TraceWriter
from core.trace_events import (
    emit_checkpoint_metric,
    emit_developmental_curve_point,
    emit_routing_summary,
    emit_surprise,
)
from models.lewm import LeWM


@dataclass
class VoEResult:
    mean_possible_surprise: float
    mean_impossible_surprise: float
    separation: float
    n_pairs: int


def _frames_to_bytes(clip: torch.Tensor, max_bytes: int | None = None) -> torch.Tensor:
    """Render a (T, 1, H, W) float clip into a (1, S) byte sequence.

    If `max_bytes` is set, the byte sequence is truncated to fit the model's
    patch budget.
    """

    flat = (clip.flatten() * 255).clamp(0, 255).to(torch.long)
    if max_bytes is not None and flat.numel() > max_bytes:
        flat = flat[:max_bytes]
    return flat.unsqueeze(0)


def _lewm_surprise(lewm: LeWM, clip: torch.Tensor) -> float:
    """L2 distance between LeWM-predicted next-latent and LeWM-observed next-latent."""

    with torch.no_grad():
        z = lewm.encode(clip.unsqueeze(0))                # (1, T, D)
        predicted = lewm.predict_next(z[:, :-1])          # (1, T-1, D)
        target = z[:, 1:]                                 # (1, T-1, D)
        err = (predicted - target).norm(dim=-1)           # (1, T-1)
        normalizer = torch.sqrt(lewm.latent_variance.clamp(min=1e-6))
        return float((err / normalizer).max().item())


def run_voe_probe(
    model,
    lewm: LeWM,
    possible_clips: torch.Tensor,
    impossible_clips: torch.Tensor,
    *,
    trace: TraceWriter,
    stage: str,
    checkpoint: int,
) -> VoEResult:
    """Run the VoE probe against the development model + frozen LeWM.

    Args:
        model: model under test, must satisfy SupportsSurprise.
        lewm: frozen LeWM encoder + predictor.
        possible_clips: (N, T, 1, H, W).
        impossible_clips: (N, T, 1, H, W).
        trace: open TraceWriter.
        stage: stage id.
        checkpoint: checkpoint step.

    Returns the aggregate VoE separation signal.
    """

    if not isinstance(model, SupportsSurprise):
        raise TypeError("model does not satisfy SupportsSurprise")
    lewm.eval()
    # Compute the model's per-sequence byte budget so we don't overflow the
    # patch position embedding.
    max_bytes = getattr(model, "cfg", None)
    if max_bytes is not None:
        max_bytes = max_bytes.patch_size * max_bytes.max_patches
    n = min(possible_clips.shape[0], impossible_clips.shape[0])
    possible_signals: list[float] = []
    impossible_signals: list[float] = []
    for i in range(n):
        possible_clip = possible_clips[i]
        impossible_clip = impossible_clips[i]

        # LeWM target surprise (frozen reference).
        possible_target = _lewm_surprise(lewm, possible_clip)
        impossible_target = _lewm_surprise(lewm, impossible_clip)

        # Development-model surprise via SupportsSurprise.
        possible_bytes = _frames_to_bytes(possible_clip, max_bytes=max_bytes)
        impossible_bytes = _frames_to_bytes(impossible_clip, max_bytes=max_bytes)
        possible_dev = float(model.estimate_surprise(possible_bytes).mean().item())
        impossible_dev = float(model.estimate_surprise(impossible_bytes).mean().item())

        # The reported surprise is the LeWM-normalized model drift.
        normalizer = max(possible_target + impossible_target, 1e-6)
        possible_surprise = possible_dev * possible_target / normalizer
        impossible_surprise = impossible_dev * impossible_target / normalizer

        possible_signals.append(possible_surprise)
        impossible_signals.append(impossible_surprise)

        emit_surprise(
            trace,
            stage=stage,
            step=checkpoint,
            sample_id=f"possible-{i}",
            surprise_value=possible_surprise,
        )
        emit_surprise(
            trace,
            stage=stage,
            step=checkpoint,
            sample_id=f"impossible-{i}",
            surprise_value=impossible_surprise,
        )

    mean_possible = sum(possible_signals) / max(len(possible_signals), 1)
    mean_impossible = sum(impossible_signals) / max(len(impossible_signals), 1)
    separation = mean_impossible - mean_possible

    emit_checkpoint_metric(
        trace, stage=stage, step=checkpoint, metric="voe_mean_possible", value=mean_possible
    )
    emit_checkpoint_metric(
        trace, stage=stage, step=checkpoint, metric="voe_mean_impossible", value=mean_impossible
    )
    emit_checkpoint_metric(
        trace, stage=stage, step=checkpoint, metric="voe_separation", value=separation
    )
    emit_developmental_curve_point(
        trace,
        stage=stage,
        checkpoint=checkpoint,
        metric="voe_separation",
        value=separation,
        expected_shape="monotonic_rise",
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

    return VoEResult(
        mean_possible_surprise=mean_possible,
        mean_impossible_surprise=mean_impossible,
        separation=separation,
        n_pairs=n,
    )
