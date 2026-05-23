# Task 39 — Developmental Harness Documentation

**Status:** ✅ complete
**Wave:** 0 (final task of the wave)
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Tasks 32–38 complete.

## Goal

Produce the documentation layer that makes Wave 0 navigable for contributors and for future agents picking up Wave A+. Without this, every Wave A task will start by re-reading planning docs to figure out the lay of the land.

This task is **only** documentation. No code.

## Required Changes

### 1. Top-level concepts page

New file: `docs/concepts/developmental-harness.md`. Outline:

1. What the developmental harness is and how it differs from the curriculum-only line.
2. The seven loops (one line each).
3. The two-axis node organization (`loop` × `knowledge_domain`).
4. The capability-contract boundary — link to `introspection.md`.
5. Persistent training state — link to `training-state.md`.
6. Node execution types — link to `execution-types.md`.
7. Developmental trace events — link to `trace.md`.
8. Validation discipline — link to `nodes.md` validation subsection.
9. The wave plan, copied (not paraphrased) from synthesis §7. Mark Wave 0 ✅ once the last task lands.

### 2. ADR index

New file: `docs/adr/README.md`. Lists every ADR with one-line summary and status. ADRs 001–006 from Tasks 32–37 should each have an entry.

### 3. Update `docs/mkdocs.yml`

Add the new pages to the navigation. Suggested ordering under a new "Developmental Harness" tab:

```yaml
- Developmental Harness:
  - Overview: concepts/developmental-harness.md
  - Introspection contracts: concepts/introspection.md
  - Training state: concepts/training-state.md
  - Execution types: concepts/execution-types.md
  - Trace events: concepts/trace.md
  - ADRs: adr/README.md
```

### 4. Update `AGENTS.md`

**Partially landed already** — a "Branch Check — Read This First" section at
the top of `AGENTS.md`, plus a relaxation note on the model-framework guardrail,
were added ahead of this task to orient agents picking up Tasks 34–38.

What remains for this task:

- Audit the existing `AGENTS.md` Branch Check section against the synthesis,
  the ROADMAP, and the final state of Tasks 32–38. Adjust wording if any
  contracts shifted during implementation (e.g. if the introspection protocol
  names changed, if `TrainingState` exposes a different sidecar pattern).
- If any newly-added concepts page (introspection, training-state,
  execution-types, trace) ends up at a different path than the Branch Check
  section anticipates, update the cross-references.
- Add a one-line pointer in the existing "Architecture" or "First Read"
  section to `PLANNING/ROADMAP.md`, so agents not reading the Branch Check
  section first still find it.

Do NOT modify the existing curriculum-only guidance. The Branch Check section
and any further additions are strictly additive.

### 5. Update `TASKS/README.md`

Move the eight Wave 0 entries (Tasks 32–39) into the index. Mark this task ✅ last, since by the time it runs the others are done.

Add a "Phase 4 (developmental harness)" subsection to the Dependency Graph with the parallel/sequential ordering from `HANDOFF-DEVELOPMENTAL-HARNESS.md`.

### 6. Changelog

Add a `## developmental-harness — wave-0` section to `docs/changelog.md`. One bullet per ADR with the headline change.

## Tests

- `mkdocs build --strict` must succeed with the new navigation.
- Every internal link in `developmental-harness.md` must resolve.

## Commit Plan

1. Concepts page + ADR index + mkdocs.yml.
2. AGENTS.md update + TASKS/README.md update + changelog.

## Done When

- `mkdocs build --strict` clean.
- New "Developmental Harness" tab visible in the rendered site.
- AGENTS.md has the new section without modifying existing sections.
- TASKS/README.md shows Wave 0 complete.
- Human is notified that Wave 0 is done and Wave A awaits architectural input.

## After This Task

**STOP.** Do not begin Wave A. The synthesis doc (§4 onward) describes the Wave A probes, but they require architectural decisions (model class, byte-level tokenizer choice, world-model variant, memory backing) that the human has reserved input on. The next move belongs to the human.
