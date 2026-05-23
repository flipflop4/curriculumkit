# ADR 006: Developmental Trace Events

## Status

Accepted.

## Context

Developmental nodes need checkpoint-indexed evidence: capability checks,
surprise values, memory access, routing summaries, expert lifecycle events, and
curve points that can be compared with `expected_curve`. The existing trace is
append-only JSONL for run control and resume.

## Decision

Keep JSONL as the trace format and add developmental events as new rows with
`type`, `ts`, and `run_id`. Legacy run-control rows keep their existing
`event` and `timestamp_iso` shape.

Developmental events are emitted through `core.trace_events` helper functions.
Future changes add new event types instead of changing the shape of an existing
event type.

## Consequences

Trace files remain easy to inspect, stream, append, diff, and recover after
partial runs. Existing resume and list-runs behaviour can ignore rows it does
not understand.

The tradeoff is that JSONL is not compact. A binary format was rejected because
Wave A analysis needs transparent evidence more than storage efficiency, and
because contributors should be able to inspect a failed run with standard text
tools.
