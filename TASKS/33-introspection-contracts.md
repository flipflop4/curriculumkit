# Task 33 — Introspection Capability Contracts

**Status:** ✅ complete
**Wave:** 0
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Task 32 complete. Read `TASKS/HANDOFF-DEVELOPMENTAL-HARNESS.md`.

## Goal

Define a small, stable set of Python `Protocol`s that describe optional model-introspection capabilities. These are the curriculum/model boundary crossing agreed in the synthesis (decision 1, section 8). No model implementations are written — only the contracts and trainer-side plumbing.

Wave A probes (deferred until human input) will consume these. Wave 0 ships only the contract surface.

## Why a Protocol, Not a Base Class

The platform must not dictate model architecture. A `Protocol` (PEP 544 structural typing) lets any model "be" a capability provider just by implementing the methods. Models that lack a capability simply don't satisfy the protocol; nodes that need it can detect this at engine load time and skip / warn cleanly.

## Required Changes

### 1. New file: `core/introspection.py`

Define exactly the following protocols. Each method's signature is **load-bearing** — Wave A and later depend on it. No additions beyond what's listed.

```python
from typing import Protocol, runtime_checkable, Any
import torch

@runtime_checkable
class SupportsConfidence(Protocol):
    """Model can produce a per-sample confidence score on a batch."""
    def predict_confidence(self, batch: Any) -> torch.Tensor:
        """Return shape (batch_size,) floats in [0, 1]. NOT logits."""

@runtime_checkable
class SupportsSurprise(Protocol):
    """Model can quantify violation-of-expectation on a sample or transition."""
    def estimate_surprise(self, observation: Any, context: Any | None = None) -> torch.Tensor:
        """Return shape (batch_size,) non-negative floats. Higher = more surprising."""

@runtime_checkable
class SupportsMemoryRead(Protocol):
    def read_memory(self, query: Any, k: int = 1) -> list[dict]:
        """Return up to k memory records. Each record is a dict with at least
        {'content': Any, 'provenance': str, 'timestamp': int}."""

@runtime_checkable
class SupportsMemoryWrite(Protocol):
    def write_memory(self, content: Any, provenance: str) -> None:
        """Persist `content` with attribution. Provenance string is opaque."""

@runtime_checkable
class SupportsRoutingTrace(Protocol):
    def route_trace(self) -> dict:
        """Return the most recent routing decision: {'experts_active': list[int], 'weights': list[float], 'entropy': float}."""

@runtime_checkable
class SupportsExpertTrace(Protocol):
    def expert_trace(self) -> dict:
        """Return current expert ecology: {'expert_ids': list[int], 'utilization': dict[int, float], 'spawned_this_step': list[int]}."""
```

### 2. Capability detection helper

In the same file, add:

```python
INTROSPECTION_PROTOCOLS = {
    "predict_confidence": SupportsConfidence,
    "estimate_surprise":  SupportsSurprise,
    "read_memory":        SupportsMemoryRead,
    "write_memory":       SupportsMemoryWrite,
    "route_trace":        SupportsRoutingTrace,
    "expert_trace":       SupportsExpertTrace,
}

def capabilities(model) -> set[str]:
    """Return the set of introspection capability names the model supports."""
    return {name for name, proto in INTROSPECTION_PROTOCOLS.items()
            if isinstance(model, proto)}

class MissingCapabilityError(RuntimeError):
    """Raised when a node's `introspection_required` is not fully satisfied by the model."""
```

### 3. Engine wiring

In `core/engine.py` (or wherever `CurriculumEngine.run` lives), at the start of each stage:

- Read the stage's `introspection_required` (if present).
- Compute `capabilities(model)`.
- If any required capability is missing, raise `MissingCapabilityError` with a clear message naming the missing capability and the stage. **No silent no-op.** (House rule #7.)
- Emit the missing/present set into the trace (Task 37 will define the event type).

### 4. Public re-export

Expose the protocols from `curriculumkit/__init__.py` under a `curriculumkit.introspection` shim:

```python
from core.introspection import (
    SupportsConfidence, SupportsSurprise,
    SupportsMemoryRead, SupportsMemoryWrite,
    SupportsRoutingTrace, SupportsExpertTrace,
    capabilities, MissingCapabilityError,
)
```

So users write `from curriculumkit.introspection import SupportsConfidence`.

### 5. Documentation

- New page: `docs/concepts/introspection.md`. Explains the protocols, why they're optional, and how to implement them on a model. Includes a minimal example: a wrapper around an existing nn.Module that satisfies `SupportsConfidence` via softmax max.
- Update `docs/concepts/engine.md` to mention the capability check at stage start.
- Add `docs/adr/002-introspection-contracts.md` covering: why Protocol over ABC, why no-op defaults are disallowed (we raise instead), why these six and not more.

## Tests

- `tests/test_introspection.py`:
  - A model class that implements two of the six protocols; assert `capabilities()` returns exactly those two.
  - A node spec with `introspection_required: ["predict_confidence"]`; assert engine raises `MissingCapabilityError` when the model lacks it.
  - A model that satisfies all six; assert no error.

## Commit Plan

1. `core/introspection.py` + re-export + engine wiring + tests.
2. Docs page + engine doc update + ADR 002.

## Done When

- Protocols importable from `curriculumkit.introspection`.
- Engine raises `MissingCapabilityError` cleanly when a stage's requirements aren't met.
- ADR 002 exists and explains the design.
- `pytest -q` green, `mkdocs build --strict` green.
