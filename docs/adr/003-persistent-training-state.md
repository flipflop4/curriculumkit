# ADR 003 — Persistent Training State

## Context

Developmental memory, social, and cohort nodes require state that survives
across stages and runs. Before this branch, curriculumkit carried model weights
through a single `run()` call and used checkpoints/traces for resume, but it did
not have a formal state object for replay buffers, memory stores, sidecar paths,
or user-managed metadata.

## Decision

We introduce a versioned `TrainingState` dataclass. The engine creates one
automatically when `state=` is omitted, updates it after each completed stage,
and saves it under `<checkpoint_root>/<run_id>/state/state.json`.

The state JSON stores metadata inline and references large or non-JSON data by
relative sidecar paths. The initial sidecar fields are `model_path`,
`optimizer_path`, `replay_buffer_path`, and `memory_store_path`.

Callbacks may return `{"model": model, "state": state}` to update the carried
state. `resume_from=<run_id>` loads the saved state when present and uses
`completed_stages` to skip finished stages.

## Consequences

- Persistent memory and cohort work now has a stable container to build on.
- Existing users do not have to pass `state=`; the engine creates and saves one.
- State is human-readable and diffable for metadata.
- Large tensors and model weights remain sidecars rather than JSON payloads.
- Unsupported schema versions raise `StateVersionError`; no silent migration is
  attempted.

## Alternatives Considered

- Class hierarchy for state components — rejected for Wave 0 because it would
  force architecture decisions about memory and replay stores.
- Pickle-only state — rejected because it is opaque, unsafe to inspect, and
  brittle across versions.
- Trace-only resume — retained as a fallback, but insufficient for future memory
  and cohort state.
- Validating `custom` — rejected. `custom` is intentionally user-managed
  metadata; JSON serialization is the only enforced boundary.
