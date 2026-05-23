# ADR 002 — Model Introspection Contracts

## Context

The developmental harness branch needs nodes that can evaluate confidence,
surprise, memory access, routing, and expert usage. Those signals live at the
model boundary. If every node invents its own probing convention, the engine
cannot validate requirements or produce trustworthy traces.

The project still should not dictate model architecture. A dense classifier, a
world model, an MoE, or a memory-augmented agent should all be able to opt into
the same contract surface.

## Decision

We define six runtime-checkable Python `Protocol`s in `core.introspection`:

- `SupportsConfidence`
- `SupportsSurprise`
- `SupportsMemoryRead`
- `SupportsMemoryWrite`
- `SupportsRoutingTrace`
- `SupportsExpertTrace`

The public shim is `curriculumkit.introspection`. Nodes declare required
capabilities with `introspection_required`; the engine checks those names at
stage start with `capabilities(model)`.

If the model does not provide a required capability, the engine raises
`MissingCapabilityError`. It also records the present and missing capability
sets in the trace when tracing is enabled.

## Consequences

- Models can opt in structurally without inheriting from a curriculumkit base
  class.
- The engine can fail before training when a node cannot be evaluated honestly.
- Developmental node authors get a stable vocabulary for capability
  requirements.
- The contract deliberately crosses the old curriculum/model boundary, but only
  through narrow optional methods.

## Alternatives Considered

- Abstract base classes — rejected because they force inheritance and make
  wrappers around existing models more awkward.
- No-op defaults — rejected because a fake confidence, memory, or routing trace
  would make developmental metrics misleading.
- Free-form capability strings only — rejected because the engine could not
  check whether the model actually provides the method.
- A larger introspection surface — rejected for Wave 0. These six capabilities
  are enough to support the agreed near-term developmental loops without making
  architecture decisions.
