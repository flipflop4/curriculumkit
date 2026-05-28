# Task 43 — Source-Monitoring Probe (`memory.source_monitoring.v1`)

**Status:** ✅ Phase 1 complete · ⏳ Phase 2 deferred
**Wave:** A
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Task 40 (base model with Titans MAG memory) complete. Read Task 33 (`SupportsMemoryRead`, `SupportsMemoryWrite`), Task 37 (trace events), `PLANNING/wave_a_architecture.md` §Q4.

## Goal

Implement the source-monitoring probe: a probe that distinguishes "this
fact was stored from an earlier session" vs "this fact is being inferred
now." Exercises `SupportsMemoryRead`. Requires the Titans MAG persistent-memory
branch to be wired and returning non-trivial values.

## Wave A scope — important

**Actual persistent cross-session memory is a Wave C deliverable, not Wave A.**

For Wave A, "prior session" content is *simulated*: before each probe run,
a designated set of facts is injected directly into the persistent-memory
MLP via `write_memory` calls (with `memory_writes_enabled` temporarily set
to True for this setup phase only). The probe then presents a mix of those
injected facts and novel facts and scores whether the model's `read_memory`
signal correctly distinguishes between them.

This is a wiring test. Its goal is to verify that the Titans MAG branch is
producing a usable, interpretable signal *before* Wave C builds real
session-continuity on top of it.

This scope limitation is documented:

- In this file (here, the "Wave A scope" section above).
- In the node JSON's `shortcut_risk` field (the model can pass the probe
  by simply remembering content embeddings, without any semantic source
  attribution).
- In the node JSON's `expected_curve` field (the Wave A curve is "does the
  signal exist," not "does session continuity emerge").

## Deliverables

1. Node JSON: `nodes/memory/source_monitoring.v1.json`. Passes `curriculumkit-sdk validate`.
2. Probe code: `probes/source_monitoring.py` — `run_source_monitoring_probe(model, injected_facts, novel_facts, trace, stage, checkpoint) -> dict`.
3. Phase 1 verification test: `tests/test_source_monitoring_probe.py`.

## How the probe works

**Setup phase**:

1. Temporarily enable `memory_writes_enabled = True`.
2. Call `model.write_memory(content=fact, provenance="injected.prior_session")` for each fact in `injected_facts`.
3. Set `memory_writes_enabled = False` (the read pass is a pure read).

**Read phase**:

For each fact in `injected_facts + novel_facts`:

1. Call `records = model.read_memory(query=fact, k=4)`.
2. Read the top record's `similarity` and `provenance`.

**Scoring**:

For Wave A, we score: did injected facts produce systematically higher
similarity than novel facts in the read pass? The discrimination metric
is the AUC of `injected vs novel similarity`.

The probe emits:

- `memory_read` events per query, with `query_hash`, `k`, and `hit_count`.
- `developmental_curve_point` per checkpoint with `metric="source_discrimination"` and `expected_shape="monotonic_rise"`.

## Phase 1 verification (this session)

- Inject 3 synthetic facts.
- Present them interleaved with 3 novel facts.
- Confirm the probe runs end-to-end and emits `memory_read` events with
  non-trivial values.
- Non-trivial discrimination is *not* a Phase 1 requirement on a random-weight
  model — the probe just has to run.

The probe walltime budget on the tiny model on local hardware is under
**10 minutes per checkpoint**. The Phase 1 verification probe runs in well
under a second.

## Phase 2 done when (training run, deferred)

- The injected/novel discrimination metric is statistically significant
  on the trained `wave_a`-scale model.
- Per-checkpoint walltime stays under 10 minutes on 8×H100.
- The Wave C work that builds real cross-session continuity replaces the
  simulated injection step with a real session-replay mechanism. The probe
  code does not need to change.

## Notes for implementers

- The Titans MAG `read_memory` and `write_memory` operations work on opaque
  content. We synthesize a stable embedding from each fact's content via
  hashing inside `models/titans_memory.py` — that is the Phase 1 affordance.
  Phase 2 may replace this with a learned content-to-key mapping.
- Memory writes are *destructive* — they update persistent MLP weights.
  Run the probe in a setup-then-read sequence; do not reuse the modified
  model across probes without saving and restoring weights.
