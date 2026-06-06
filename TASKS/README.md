# Implementation Task Log

Ordered prompt documents for building the AI Curriculum Platform (MVP).

Each document is self-contained: an agent reading it cold should have enough context to act on it without reading the planning docs. Prerequisites are listed explicitly in each document.

---

## Task Sequence

| # | Document | Description | Status |
|---|----------|-------------|--------|
| 00 | [00-prerequisites.md](00-prerequisites.md) | Human decisions: repo name, package name, licensor, domain | ✅ complete |
| 01 | [01-repo-scaffold.md](01-repo-scaffold.md) | Folder structure, LICENSE files, README, CONTRIBUTING, CLA | ✅ complete |
| 02 | [02-node-schema.md](02-node-schema.md) | JSON Schema for capability nodes + two canonical node specs | ✅ complete |
| 03 | [03-dataset-adapters.md](03-dataset-adapters.md) | torchvision adapters + unified sample API | ✅ complete |
| 04 | [04-progression-engine.md](04-progression-engine.md) | Stage sequencing, threshold/max_epochs, weight carry-forward | ✅ complete |
| 05 | [05-evaluation-runner.md](05-evaluation-runner.md) | Evaluation runner, metric registry, EvaluationResult | ✅ complete |
| 06 | [06-callback-interface.md](06-callback-interface.md) | on_stage_complete callback, forward-compat state dict return | ✅ complete |
| 07 | [07-module-mix.md](07-module-mix.md) | curriculum.mix() primitive and MixDataset | ✅ complete |
| 08 | [08-integration.md](08-integration.md) | End-to-end integration test — MVP acceptance gate | ✅ complete |
| 09 | [09-contributor-sdk.md](09-contributor-sdk.md) | CLI: new-node, validate, check-adapter | ✅ complete |
| 10 | [10-docs-setup.md](10-docs-setup.md) | MkDocs site, node registry page generation | ✅ complete |
| 11 | [11-ci-cd.md](11-ci-cd.md) | GitHub Actions: CI, docs deploy, CLA bot | ✅ complete |
| 12 | [12-cifar10-node.md](12-cifar10-node.md) | CIFAR-10 node via SDK — validates contributor path | ✅ complete |
| 13 | [13-docs-content.md](13-docs-content.md) | Write real content for all stubbed docs pages | ✅ complete |
| 14 | [14-prelaunch-human.md](14-prelaunch-human.md) | Human: licensor, domain, GitHub Pages, branch protection, go public | ⬜ Human |
| 15 | [15-foundation-correctness.md](15-foundation-correctness.md) | Scheduler dead branch, normalize_imagenet fix, MixDataset offsets, auto_advance fix | ✅ complete |
| 16 | [16-transforms-registry.md](16-transforms-registry.md) | Transforms registry expansion + parameterised form | ✅ complete |
| 17 | [17-metrics-registry.md](17-metrics-registry.md) | Metrics registry expansion + metric_kwargs + regression path | ✅ complete |
| 18 | [18-node-expansion.md](18-node-expansion.md) | 10 torchvision-backed nodes + adapter dispatch | ✅ complete |
| 19 | [19-engine-memory-cleanup.md](19-engine-memory-cleanup.md) | save_checkpoints, cleanup_datasets, cache_data_root, on_epoch_end, on_run_complete | ✅ complete |
| 20 | [20-engine-ergonomics.md](20-engine-ergonomics.md) | device, seed, dataloader knobs, lr/loss/optimizer hooks, early stopping, per-stage thresholds | ✅ complete |
| 21 | [21-trace-and-resume.md](21-trace-and-resume.md) | Structured JSONL trace + resume_from | ✅ complete |
| 22 | [22-mix-and-prerequisites.md](22-mix-and-prerequisites.md) | Mix weights/threshold API + prerequisite warnings | ✅ complete |
| 23 | [23-sdk-improvements.md](23-sdk-improvements.md) | sdk list-nodes, doctor, run, list-runs; new-node flags | ✅ complete |
| 24 | [24-requirements-gap-sweep.md](24-requirements-gap-sweep.md) | Additional vision nodes + optional text/audio/agent starter adapters | ✅ complete |
| 25 | [25-taxonomy-expansion.md](25-taxonomy-expansion.md) | Broaden schema: new modalities, category/phase/pressures fields (additive) | ✅ complete |
| 26 | [26-cognitive-nodes.md](26-cognitive-nodes.md) | Synthetic cognitive nodes: arithmetic, logic, N-back, delayed recall, few-shot | ✅ complete |
| 27 | [27-structural-stress.md](27-structural-stress.md) | Interleave / spiral schedulers + novelty (OOD) holdouts | ✅ complete |
| 28 | [28-consolidation-callbacks.md](28-consolidation-callbacks.md) | Real consolidation callbacks: replay_memory, sleep_phase, freeze_module, prune_unused, evaluate_routing_entropy | ✅ complete |
| 29 | [29-multimodal-perception.md](29-multimodal-perception.md) | Multimodal nodes: image-caption (Flickr30k), audio-video sync (UCF101) | ✅ complete |
| 30 | [30-tool-use-nodes.md](30-tool-use-nodes.md) | Tool-use nodes: calculator, sandboxed shell, HTTP API | ✅ complete |
| 31 | [31-docs-and-runbook.md](31-docs-and-runbook.md) | Update AGENTS.md, docs, regenerated node docs, runbook | ✅ complete |
| — | [HANDOFF-DEVELOPMENTAL-HARNESS.md](HANDOFF-DEVELOPMENTAL-HARNESS.md) | Branch-specific handoff — read before any Wave 0 task | — |
| 32 | [32-developmental-schema.md](32-developmental-schema.md) | Schema: developmental fields + `node_execution_type` (additive) | ✅ complete |
| 33 | [33-introspection-contracts.md](33-introspection-contracts.md) | Python `Protocol`s for confidence / surprise / memory / routing / experts | ✅ complete |
| 34 | [34-persistent-state-object.md](34-persistent-state-object.md) | Versioned cross-run `TrainingState` + engine wiring | ✅ complete |
| 35 | [35-model-supplier-signature.md](35-model-supplier-signature.md) | Engine accepts `model` or model-factory callable | ✅ complete |
| 36 | [36-environment-cohort-execution-types.md](36-environment-cohort-execution-types.md) | Dispatch for `environment` / `cohort` node types (stubs) | ✅ complete |
| 37 | [37-developmental-trace.md](37-developmental-trace.md) | Trace events: curves, surprise, memory, routing, expert events | ✅ complete |
| 38 | [38-sdk-validate-developmental.md](38-sdk-validate-developmental.md) | `curriculumkit-sdk validate` enforces developmental discipline | ✅ complete |
| 39 | [39-developmental-docs.md](39-developmental-docs.md) | Concepts pages, ADR index, AGENTS.md update, changelog | ✅ complete |
| 40 | [40-base-model.md](40-base-model.md) | Wave A base model: BLT I/O + recurrent-depth MoE Loop + Mamba-2 stripe + Titans MAG. tiny/wave_a scale switch | ✅ complete |
| 41 | [41-calibration-probe.md](41-calibration-probe.md) | `self.calibration.batch_accuracy_prediction.v1` — ECE probe exercising `SupportsConfidence` | ✅ complete |
| 42 | [42-voe-probe.md](42-voe-probe.md) | `world.violation_expectation.v1` — LeWM-backed VoE probe exercising `SupportsSurprise` | ✅ complete |
| 43 | [43-source-monitoring-probe.md](43-source-monitoring-probe.md) | `memory.source_monitoring.v1` — read/write_memory wiring test (Wave A scope; real session continuity is Wave C) | ✅ complete |
| 44 | [44-routing-summarizer.md](44-routing-summarizer.md) | Offline trace summarizer — recurrence-depth curves, expert-activation heatmap, MAG gate distribution | ✅ complete |
| 45 | [45-micro-scale-config.md](45-micro-scale-config.md) | Add `ModelScale.MICRO` (hidden_dim=768, ~120–150M params) — budget-constrained Phase 2 training target | ✅ complete |
| 46 | [46-training-script.md](46-training-script.md) | `scripts/train_wave_a.py` — main training loop with INT8 Adam, gradient checkpointing, probe invocation | ✅ complete |
| 47 | [47-data-pipeline.md](47-data-pipeline.md) | Data preparation: FineWeb-Edu ≥4, synthetic vision, synthetic math, CodeParrot Python — ~5 GB total | ✅ complete |
| 48 | [48-phase2-training-run.md](48-phase2-training-run.md) | Cloud execution: LeWM pre-training, 10-checkpoint MICRO training run, exit gate evaluation | ⬜ pending |

Update status: ⬜ pending → 🔄 in progress → ✅ complete → ❌ blocked

> **Phase 4 (Tasks 32–39) lives on the `developmental-self-awareness-curriculum` branch.** Different guardrails — see `HANDOFF-DEVELOPMENTAL-HARNESS.md`. Wave 0 stops at Task 39 for human input before Wave A.
>
> **Wave A (Tasks 40–44)** delivers the Phase 1 (local) implementation of the base model and the four measurement probes. **Tasks 45–48** are the budget-constrained Phase 2: MICRO scale config, training script, data pipeline, and the cloud training run itself. See `PLANNING/wave_a_phase2_plan_review.md`.

---

## Dependency Graph

```
00 (human) → 01 → 02 → 03 → 04 → 05 → 08 (MVP gate)
                              ↑         ↑
                         06 ──┘    07 ──┘
                         
08 → 09 → 10 → 11 → 12 → 13 → 14 (human: go public)

Phase 2 (enhancements):

15 (correctness) → 16, 17, 18 (parallel registries+nodes) → 19 → 20 → 21 (sequential engine waves) → 22 → 23

Phase 3 (developmental substrate):

25 (taxonomy) → 26, 27, 28, 29, 30 (parallel waves) → 31 (docs)

Phase 4 (developmental harness — branch `developmental-self-awareness-curriculum`):

32, 34, 35  (parallel — disjoint files)
              ↓
33 (needs 32) ──→ 37 (needs 33, 34)
              ↓                ↓
38 (needs 32)              36 (needs 32, 35)
              ↓                ↓
              └─→ 39 (final docs; needs 32–38) ──→ STOP for human input before Wave A
```

Tasks 05, 06, 07 can run in parallel once 04 is complete.  
Tasks 12 and 13 are sequential — docs reference the CIFAR-10 node.
Tasks 16, 17, 18 can run in parallel after Task 15 lands. Tasks 19,
20, 21 must run sequentially — they all touch `core/engine.py`.

---

## MVP Gate

**Task 08 is the MVP acceptance test.** When `python -m pytest tests/test_integration.py` passes, the MVP is done.

Tasks 09, 10, 11 are pre-launch hardening — important, but the core platform is proven at Task 08.

---

## Key Decisions — All Resolved

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Package name | `curriculumkit` | `curriculum` taken on PyPI; reads as infrastructure |
| Import alias | `import curriculumkit as curriculum` | Clean public API; internal modules use actual names |
| Core license | BUSL-1.1 → Apache 2.0 in 4 years | Commercial protection with credible open future |
| Node license | CC-BY-4.0 | Nodes are data/knowledge, not software |
| SDK license | Apache 2.0 | Fully permissive, includes patent grant |
| Framework | **PyTorch. This is the stated v1 scope, not a limitation.** | Own it; no framework abstraction in v1 |
| Training protocol | Built-in PyTorch loop + `trainer=` callable override | Engine orchestrates; user controls training strategy |
| Callback return | Duck-typed: model or `{"model": ...}` dict both accepted | Forward-compat with future full state object |
| Node registry (v1) | File-based in `/nodes/` | No package server needed for MVP |
| Mix ID | SHA-256 of sorted source IDs, 8-char prefix | Deterministic, order-independent |
| Docs | MkDocs + Material, GitHub Pages | Standard in ML ecosystem |
| CLA | Licence-grant (not copyright transfer), CLA Assistant | Contributor-friendly, legally sufficient |

---

## What Is Not in This Plan (Post-Phase-2)

Items pulled forward into Phase 2 (Tasks 15–23):

- Default trainer device handling → Task 20
- Mix threshold formalisation → Task 22
- Curriculum trace logging → Task 21
- Resume-from-checkpoint → Task 21
- Memory/cleanup hooks for constrained machines → Task 19

Still post-Phase-2:

- DAG-based curriculum traversal (scheduler interface is ready for it)
- Synthetic generators (`generator` field reserved in schema)
- Multidimensional competency scores (`competencies` field reserved in EvaluationResult)
- Formal training state object (callback design accommodates it)
- Remote node registry / package server
- PyPI publish workflow
- Non-PyTorch adapters (JAX, TensorFlow)
- `curriculum.lock.yaml` serialisable run configs
- `curriculum.run_env()` for persistent environment tasks
