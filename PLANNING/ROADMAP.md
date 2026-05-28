# Developmental Harness Roadmap

The operational tracker for the `developmental-self-awareness-curriculum` branch.

This document is **living**. Update it as work lands. It is shorter than the planning docs on purpose — its job is to make the current state legible at a glance.

Three companion documents, none of which this duplicates:

- `PLANNING/developmental_curriculum_synthesis.md` — the theoretical agreement. The "why" lives there.
- `TASKS/HANDOFF-DEVELOPMENTAL-HARNESS.md` — house rules every agent reads first.
- `TASKS/README.md` — the implementation queue and status table.

Wave A planning documents:

- `PLANNING/wave_a_phase1_review.md` — five code issues fixed before Phase 2 (all confirmed applied 2026-05-28).
- `PLANNING/wave_a_phase2_plan.md` — original Phase 2 spec (8×H100, 50B bytes). Superseded for execution purposes.
- `PLANNING/wave_a_phase2_plan_review.md` — **authoritative execution plan**. Budget-constrained: MICRO scale model, 5B bytes, single rented GPU, ~$20–100. Read this, not the original plan.

---

## Status Snapshot

| Wave | Title | Status | Next Action |
|------|-------|--------|-------------|
| 0 | Platform substrate | ✅ done (8/8) | Stop for Wave A input |
| A | Measurement primitives | ✅ Phase 1 done (5/5); 🔄 Phase 2 in progress (Tasks 45–47 ✅, Task 48 pending) | Prepare data locally; run Task 48 on local RTX 2080 |
| B | World model + metacognition + content | ⏳ planned | Drafted after Wave A delivers measurement |
| C | Persistent memory substrate | ⏳ planned | After Wave B baseline exists |
| D | Social school in simulation | ⏳ planned | Needs cohort + persistent state mature |
| E | Architecture plasticity | ⏳ planned | After plasticity contracts have probes (Wave A) |
| F | Real-world bridge | ⏳ planned | Last; needs mature harness + safety review |

Legend: 🔄 in progress · ⏳ planned · 🔒 blocked · ✅ done

---

## Wave 0 — Platform Substrate

**Goal**: ship the contracts that every later wave will plug into. No model code, no actual developmental nodes — only the surface that lets them exist.

**Tasks**: 32–39 (see `TASKS/README.md`).

**Status detail**:

- ✅ Task 32 — Schema fields and `node_execution_type` (additive).
- ✅ Task 33 — Introspection protocols.
- ✅ Task 34 — Persistent training-state object.
- ✅ Task 35 — Model-supplier signature.
- ✅ Task 36 — Environment / cohort dispatch stubs.
- ✅ Task 37 — Developmental trace events.
- ✅ Task 38 — SDK validate enforcement.
- ✅ Task 39 — Docs, ADRs, AGENTS.md update.

**Done when**: all eight tasks ✅, `pytest -q` and `mkdocs build --strict` green, six ADRs in `docs/adr/`, new "Developmental Harness" tab in the rendered site.

**Exit gate**: when Task 39 lands, **STOP**. Wave A requires human architectural input (see next section).

---

## Pre-Wave-A Input — ✅ All resolved

All seven pre-Wave-A questions are answered in `PLANNING/wave_a_architecture.md`. That document is the source of truth; the summary below is for navigation only.

| # | Question | Decision |
|---|----------|----------|
| 1 | Base model class | Recurrent-depth transformer: Prelude/Loop/Coda with fine-grained MoE, Mamba-2 SSM stripe. Huginn/OpenMythos style. |
| 2 | Tokenization | Byte-level, BLT fixed-4-byte patches for Wave A; entropy patcher deferred to Wave B. |
| 3 | World-model variant | LeWM as the Wave A VoE probe encoder; BabyZWM visual diet for Wave B training; ZWM framework for Wave B+ scoring. |
| 4 | Memory architecture (Wave C) | Titans MAG (persistent MLP + contextual branch + gate). Surprise-gated SGD write mechanism deferred to Wave C. |
| 5 | Cohort target (Wave D) | Decision deferred; Wave D stub (Task 36) is architecture-neutral. Revisit before Wave D drafting. |
| 6 | Compute budget | Budget-constrained: `micro` scale (~120–150M params), 5B bytes, single A100 40GB or RTX 4090, ~$20–100. See `PLANNING/wave_a_phase2_plan_review.md`. |
| 7 | Wave F deferral | Confirmed last. No sub-pieces move earlier at Wave A/B scale. |

---

## Wave A — Measurement Primitives

**Goal**: before adding any developmental nodes, build the probes that tell us whether *any* curriculum is producing development. The review's strongest insight: "measurement before expansion."

**Two-phase delivery**: Phase 1 is the local implementation (code, contracts, probe logic, node JSON, trace emission, analysis tooling, all verified on the "tiny" model on local hardware). Phase 2 is a budget-constrained training run on the `micro` scale (see `PLANNING/wave_a_phase2_plan_review.md`); the `wave_a`-scale run is reserved for when funding is secured.

**Status detail**:

- ✅ Task 40 — Base model: recurrent-depth MoE with BLT I/O, Mamba-2 stripe, Titans MAG. `tiny` / `wave_a` scale switch. Satisfies all six introspection contracts.
- ✅ Task 41 — Calibration probe (`self.calibration.batch_accuracy_prediction.v1`). ECE; exercises `SupportsConfidence`.
- ✅ Task 42 — Violation-of-expectation probe (`world.violation_expectation.v1`). LeWM as frozen latent encoder; exercises `SupportsSurprise`.
- ✅ Task 43 — Source-monitoring probe (`memory.source_monitoring.v1`). Wave A scope = wiring test for Titans MAG; real session continuity is Wave C.
- ✅ Task 44 — Routing/depth/MAG trace summarizer. Offline analyzer producing recurrence-depth curves, expert-activation heatmaps, MAG gate distributions.

**Backlog (Wave A → Wave B)**: contradiction-revision probe (`memory.contradiction_revision.v1`) — first item in the queue when Phase 2 surfaces signal worth iterating on.

**Phase 1 exit gate (now met)**: every probe runs end-to-end against a tiny random-weight checkpoint, emits the correct trace events, and the offline summarizer produces the three required outputs without error. All 365 tests pass.

**Phase 2 exit gate**: every probe runs against a trained `micro`-scale checkpoint; at least one probe shows a monotonic signal over the 10 checkpoints (thresholds: VoE separation ≥ 0.02, source AUC ≥ 0.57, ECE decreasing); per-checkpoint probe walltime ≤ 5 minutes. See `PLANNING/wave_a_phase2_plan_review.md` for full criteria.

---

## Wave B — World Model + Metacognition + Content Acquisition Begins

**Goal**: the first wave where the model is actually *learning content* under developmental pressure. Content acquisition is concurrent with the developmental loops from here on.

**Planned node families**:

- BabyZWM-style developmental visual diet (`vision_world` + `physics_intuitive`).
- Object permanence, containment, contact causality via counterfactual perturbation.
- Self-calibration and abstention nodes scoring action selection (not verbal confidence).
- **Byte-level language acquisition begins.** FineWeb-Edu through a byte tokenizer. Perplexity tracked in bits/byte across checkpoints.
- Generative math (`math_symbolic`) at controlled difficulty.
- Existing torchvision nodes recategorized under `vision_world`.

**Exit gate**: at least one (loop × knowledge_domain) cell produces a measurable developmental curve in the predicted shape (`expected_curve`).

---

## Wave C — Persistent Memory Substrate

**Goal**: from working memory to lived continuity. The persistent state object (Task 34) starts being actually used.

**Planned node families**:

- Episodic session continuity.
- Source monitoring (training, not just probing).
- Contradiction revision (training).
- Semantic consolidation tied to the existing `sleep_phase` callback, with the mutation now *scored* as a node.

**Exit gate**: a model can be paused, restarted, and demonstrably uses prior-session information to change current-session behaviour. Without this, "self" has nothing temporal to be a self of.

---

## Wave D — Social School in Simulation

**Goal**: the smallest cohort that produces measurable development from peer signal.

**Planned node families**:

- Joint attention.
- False belief, second-order belief in scripted worlds.
- Pedagogy reception (recognize teaching utterances and learn faster from them).
- **Pedagogy production** — model teaches a smaller student; scored on student's improvement, not on teacher's verbal output. The highest-signal node in the wave.

**External anchors required** (per the synthesis warning that cohort signal is not free): held-out reality checks, adversarial teachers, periodic naive resets, provenance tracking.

**Exit gate**: a student model trained inside the school outperforms a same-size student trained on the same raw content but without the social loop.

---

## Wave E — Architecture Plasticity

**Goal**: make model structure a developmental variable. Routing, depth, expert spawning, and consolidation are scored — not just measured.

**Planned node families**:

- Depth allocation under varying reasoning load.
- Expert routing under domain shift.
- Expert spawning on novelty.
- Memory write policy gated by surprise.
- Sleep-then-transfer as a node (not just a callback side-effect).
- Interference recovery across sequential tasks.

**Exit gate**: at least one plasticity decision (depth, routing, expert spawn) demonstrably improves under curriculum pressure vs a fixed-architecture baseline.

---

## Wave F — Real-World Bridge

**Goal**: cross the reality gap, cautiously.

**Staged ladder** (each rung is a sub-task):

1. Mock email / calendar — synthetic, no live services.
2. Sandboxed local tools.
3. Browser tasks against mock services.
4. Human-reviewed dry runs of real-world tasks.
5. Consent-gated live tasks with rollback.

**Exit gate**: at least one live task class executes safely with documented consent, rollback, and provenance.

---

## Parking Lot — Ideas Raised But Not Yet Placed

Recording these here so they don't disappear. Each one is a candidate for a future wave or a sub-task; none are committed.

- **Self-mirror test** — given a sample of generated text, decide whether the current model produced it. Speculative but conceptually clean. Possibly Wave A+ once introspection is mature.
- **Pedagogy production as alignment substrate.** The pedagogy-production node (Wave D) may double as alignment signal — "did the model teach a smaller student to do the *right* thing?" Worth investigating after Wave D baseline.
- **Cultural transmission across model generations.** N rounds of teacher→student where the curriculum measures what survives, mutates, dies. Wave D+ or a dedicated experiment.
- **Negative capability / ambiguity tolerance.** Explicit training on staying with unresolved states. Probably a sub-family of `metacognitive` loop nodes.
- **Mortality / scarcity nodes.** Episodes have ends; compute is finite; opportunity costs are real. Speculative but interesting if Wave D shows convergence problems.
- **Identity stability under manipulation.** Adversarial prompts, sycophancy invitations, jailbreak attempts as a *developmental* node where stability is the trained competence. Wave D or later; needs ToM nodes mature.
- **Aesthetic / taste / curation nodes.** `intrinsic.taste.*`. The substrate of judgment in domains with no ground truth.
- **Boredom / saturation nodes.** Detecting over-mastery and disengaging. Probably Wave E (a plasticity decision).
- **Knowledge-substrate breadth**: `world_facts`, `audio_world`, `procedural` and `code` pillars haven't been concretely scoped in the wave plan. Wave B is heavy on `vision_world`, `physics_intuitive`, `lang_bytes`, `math_symbolic`. The remaining pillars need a placement decision — likely Wave B+ as parallel content streams once the harness has proven it works on the first four.
- **Multimodal grounding nodes** beyond what currently exists in `multimodal/` — image-action-language triples, video-narration alignment with action prediction. Wave B or C.
- **Tool-use as developmental loop.** Existing `tooluse` nodes are competence tests; we don't yet have tool-use nodes that close the *action* loop (try → observe → revise). Wave B-C boundary.

---

## How to Update This Roadmap

- **When a task lands**: update its checkbox in the Wave 0 status detail. If the wave completes, flip the wave's row in the snapshot.
- **When you decide a Pre-Wave-A question**: move it from section 4 to a new file `PLANNING/wave_a_architecture.md` and reference that file as the answer.
- **When something in the parking lot becomes urgent**: promote it into a wave's planned node list and date the move in a one-line edit log at the bottom of this doc.
- **When a wave's exit gate changes**: it's worth a sentence explaining why, not a silent edit. Future-us will be confused otherwise.

---

## Edit Log

- 2026-05-23: roadmap created. Wave 0 in progress (Task 32 complete). Waves A–F outlined. Parking lot seeded with ideas from synthesis §11 and prior planning docs.
- 2026-05-23: Wave 0 complete (Tasks 32–39). Stop for human Wave A architecture input.
- 2026-05-27: Wave A Phase 1 complete (Tasks 40–44). Base model, calibration probe, VoE probe, source-monitoring probe, and trace summarizer all implemented and tested against the `tiny` model on local hardware. Phase 2 (rented-GPU training run on `wave_a` scale) deferred until budget lands.
- 2026-05-28: Phase 2 replanned as budget-constrained run. New `micro` scale (hidden_dim=768, ~120–150M params), 5B bytes of data, single A100 40GB or RTX 4090, estimated $20–100. Tasks 45–48 created. Execution plan: `PLANNING/wave_a_phase2_plan_review.md`.
- 2026-05-28: Task 45 complete. `ModelScale.MICRO` added to `models/config.py`. MoE bf16 dtype cast bug fixed in `models/loop_block.py`. MICRO smoke tests added (CPU + GPU bf16). 373/373 tests pass.
- 2026-05-28: Tasks 46–47 complete. `scripts/train_wave_a.py` (INT8 Adam, gradient checkpointing, probe invocation, 10-step smoke-test passes on RTX 2080 Max-Q), `scripts/prepare_lewm.py`, and four data-pipeline scripts (`prepare_{lang,vision,math,code}.py`, `validate_data.py`) written. `pytest -q` → 375/375 pass.
- 2026-05-28: Task 48 updated — full 5B-byte run targets local RTX 2080 Max-Q, not rented cloud GPU. Use `--dtype fp16` (Turing lacks native bf16 tensor cores). Cloud GPU is not in plan until funded run on 8×H100.
