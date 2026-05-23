from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class SupportsConfidence(Protocol):
    """Model can produce a per-sample confidence score on a batch."""

    def predict_confidence(self, batch: Any) -> torch.Tensor:
        """Return shape (batch_size,) floats in [0, 1]. NOT logits."""
        ...


@runtime_checkable
class SupportsSurprise(Protocol):
    """Model can quantify violation-of-expectation on a sample or transition."""

    def estimate_surprise(
        self,
        observation: Any,
        context: Any | None = None,
    ) -> torch.Tensor:
        """Return shape (batch_size,) non-negative floats. Higher = more surprising."""
        ...


@runtime_checkable
class SupportsMemoryRead(Protocol):
    def read_memory(self, query: Any, k: int = 1) -> list[dict]:
        """Return up to k memory records.

        Each record is a dict with at least {'content': Any, 'provenance': str,
        'timestamp': int}.
        """
        ...


@runtime_checkable
class SupportsMemoryWrite(Protocol):
    def write_memory(self, content: Any, provenance: str) -> None:
        """Persist `content` with attribution. Provenance string is opaque."""
        ...


@runtime_checkable
class SupportsRoutingTrace(Protocol):
    def route_trace(self) -> dict:
        """Return the most recent routing decision.

        Expected shape: {'experts_active': list[int], 'weights': list[float],
        'entropy': float}.
        """
        ...


@runtime_checkable
class SupportsExpertTrace(Protocol):
    def expert_trace(self) -> dict:
        """Return current expert ecology.

        Expected shape: {'expert_ids': list[int], 'utilization': dict[int, float],
        'spawned_this_step': list[int]}.
        """
        ...


INTROSPECTION_PROTOCOLS = {
    "predict_confidence": SupportsConfidence,
    "estimate_surprise": SupportsSurprise,
    "read_memory": SupportsMemoryRead,
    "write_memory": SupportsMemoryWrite,
    "route_trace": SupportsRoutingTrace,
    "expert_trace": SupportsExpertTrace,
}


def capabilities(model) -> set[str]:
    """Return the set of introspection capability names the model supports."""
    return {
        name
        for name, proto in INTROSPECTION_PROTOCOLS.items()
        if isinstance(model, proto)
    }


class MissingCapabilityError(RuntimeError):
    """Raised when a node's introspection requirements are not fully satisfied."""
