# Handoff — Developmental Harness Branch

You are working on the **`developmental-self-awareness-curriculum`** branch of curriculumkit. This branch turns the curriculum layer into a developmental harness for self-aware intelligence. It is a distinct line of work from the curriculum-only MVP track on `main` — the original guardrail "the curriculum stays a curriculum" does not apply here.

Read this document fully before picking up any task numbered 32 or higher.

---

## Canonical Reference Documents

Read in this order:

1. `PLANNING/developmental_curriculum_synthesis.md` — the agreement. The locked decisions are in section 8; the wave plan is in section 7; the knowledge-substrate axis is in section 5; the seven developmental loops are in section 4.
2. `PLANNING/self_aware_curriculum_nodes.md` and `PLANNING/developmental_self_awareness_curriculum_review.md` — historical context for the synthesis. Where the synthesis and these disagree, **the synthesis wins**.
3. `PLANNING/deveopmental_curriculum.md` — the original framing.
4. `PAPERS_AND_REPOS/` — architectural commitments inherited from these papers:
   - `Fast Byte Latent Transformer.pdf` — byte-level language, not BPE.
   - `world_models/zwm/zwm.md` — developmental visual diet, zero-shot causal probing, checkpoint trajectories.
   - `world_models/le-wm/` — JEPA-style latent world models, violation-of-expectation evaluation.
   - `Memory/titans.md` — persistent memory.
   - `adaptive_modular_ai_systems_research_brief.md` — recurrent-depth, MoE, dynamic expert spawning.
5. `AGENTS.md` — the curriculum-only orientation. Use it for repo conventions (validation ladder, common change patterns, runtime-state locations). **Ignore** the "Guardrails — Do not silently broaden scope from curriculum interfaces into model framework design" rule for this branch; this branch crosses that boundary on purpose, via narrow optional contracts.

---

## What Is and Is Not in Scope for Wave 0

**In scope (Tasks 32–39):**

- Additive schema changes (new optional fields).
- Python `Protocol` classes describing model-introspection capabilities, with no-op defaults.
- A persistent training-state object that survives across runs.
- An engine signature that accepts either a model or a model-factory.
- `environment` / `cohort` node execution types as schema + dispatch stubs (no actual environments or cohorts yet).
- Trace expansion (checkpoint-indexed curves, surprise, memory events, routing summaries).
- SDK validation enforcement for `category: "developmental"` nodes.
- Documentation and ADRs for everything above.

**Out of scope for Wave 0:**

- Any model implementation. No model code is written in Wave 0.
- Any actual environment, cohort, or developmental node implementation. Wave 0 only adds the contracts; Wave A and later add the probes that exercise them.
- Architecture decisions (recurrent depth, MoE, byte-level tokenization, memory architecture). These wait for the human's input at the Wave 0 → Wave A boundary.

**At the end of Wave 0, stop and surface the work for review.** Do not begin Wave A until the human has had a chance to input architectural direction.

---

## House Rules — Apply to Every Task in This Wave

These are non-negotiable for the developmental-harness branch.

1. **Additive only.** Existing nodes must continue to validate and existing tests must continue to pass. No required field is added without a default; no enum value is removed; no public API parameter is renamed.

2. **Modularity.** Every new contract is a small interface with a no-op default. Concrete behaviour lives behind it. The introspection contract is a `Protocol`, not a base class; the persistent-state object is a record, not a manager; the trace extension is a new event type, not a replacement.

3. **Documentation is part of the task.** Every task lands at least one of: a new `docs/concepts/*.md` page, an update to an existing concepts page, or a `docs/adr/NNN-title.md` decision record. A task that touches public surface area without updating docs is incomplete.

4. **ADRs for every cross-boundary decision.** The introspection contract, the persistent-state object schema, the model-factory signature, and the developmental-trace event schema each get their own ADR. Format: short — context, decision, consequences, alternatives considered.

5. **Commit cadence.** Each task lands as **1–3 focused commits** with clear messages. Suggested commit boundaries are included in each task's "Commit plan" section. Commit messages follow the existing repo style — imperative, no co-author trailer unless explicitly asked.

6. **Validation ladder before commit.** From `AGENTS.md`:
   ```bash
   .venv/bin/python -m py_compile path/to/file.py
   .venv/bin/python -m pytest -q tests/test_relevant_file.py
   .venv/bin/python -m pytest -q
   .venv/bin/python -m ruff check adapters core curriculumkit sdk tests scripts
   .venv/bin/mkdocs build --strict -f docs/mkdocs.yml
   git diff --check
   ```
   The lightest validation that proves the change.

7. **No silent failures.** New contracts must raise on misuse, never silently no-op past a missing capability. The platform's value depends on the trace being trustworthy.

8. **No model architecture decisions.** If a task would require deciding something about the model's internals (number of experts, depth budget, tokenizer choice, memory architecture), stop and escalate. That decision belongs to the human.

9. **Two-axis discipline.** Every developmental field added in Task 32 has a single, narrow purpose. `loop` says what pressure the node applies; `knowledge_domain` says what content body it builds. Do not collapse these axes; do not invent third axes.

10. **The synthesis is the spec.** If a task and `developmental_curriculum_synthesis.md` disagree, the synthesis wins; flag the discrepancy and update the task before proceeding.

---

## Wave 0 Task Sequence

| # | Document | Purpose | Depends On |
|---|----------|---------|------------|
| 32 | `32-developmental-schema.md` | Add the developmental-node fields and `node_execution_type` to `nodes/schema.json` | — |
| 33 | `33-introspection-contracts.md` | Python `Protocol`s for confidence / surprise / memory / routing / experts | 32 |
| 34 | `34-persistent-state-object.md` | Versioned cross-run training-state store | — |
| 35 | `35-model-supplier-signature.md` | Engine accepts model or model-factory | — |
| 36 | `36-environment-cohort-execution-types.md` | Dispatch for `environment` / `cohort` node types (stubs) | 32, 35 |
| 37 | `37-developmental-trace.md` | Trace event types for ability curves, surprise, memory, routing | 33, 34 |
| 38 | `38-sdk-validate-developmental.md` | `curriculumkit-sdk validate` enforces developmental fields | 32 |
| 39 | `39-developmental-docs.md` | Concepts page + ADRs + AGENTS.md update for the branch | 32–38 |

Tasks 32, 34, 35 can run in parallel (they touch disjoint files). The rest are sequenced.

---

## When Wave 0 Is Done

Wave 0 is complete when:

- All eight tasks are marked ✅ in `TASKS/README.md`.
- `pytest -q` is green.
- `mkdocs build --strict` is green.
- Every existing node still validates against the extended schema.
- The new `docs/concepts/developmental-harness.md` page renders.
- At least four ADRs exist in `docs/adr/`.

**At that point, stop and notify the human.** Wave A drafting requires architectural input that has not yet been given.
