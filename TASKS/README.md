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

Update status: ⬜ pending → 🔄 in progress → ✅ complete → ❌ blocked

---

## Dependency Graph

```
00 (human) → 01 → 02 → 03 → 04 → 05 → 08 (MVP gate)
                              ↑         ↑
                         06 ──┘    07 ──┘
                         
08 → 09 → 10 → 11 → 12 → 13 → 14 (human: go public)
```

Tasks 05, 06, 07 can run in parallel once 04 is complete.  
Tasks 12 and 13 are sequential — docs reference the CIFAR-10 node.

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

## What Is Not in This Plan (Post-MVP)

- Default trainer device handling: `_DefaultTrainer` does not move tensors to the model's device. GPU users must supply a custom `trainer=` callable (see `examples/cifar10_standalone.py` for the pattern). The default trainer should eventually detect the model's device and move batches accordingly.
- Mix threshold formalisation: currently `MixNode.to_node_spec()` uses `min` of source thresholds (MNIST 0.92 + Fashion 0.88 → mix uses 0.88). This is reasonable for a generalisation stage but is an implicit policy, not a declared one. When the mix node spec is formalised, the threshold derivation rule should be explicit and configurable (`min`, `max`, `mean`, or user-supplied).
- DAG-based curriculum traversal (scheduler interface is ready for it)
- Synthetic generators (`generator` field reserved in schema)
- Multidimensional competency scores (`competencies` field reserved in EvaluationResult)
- Formal training state object (callback design accommodates it)
- Remote node registry / package server
- PyPI publish workflow
- Non-PyTorch adapters (JAX, TensorFlow)
- `curriculum.lock.yaml` serialisable run configs
- Curriculum trace logging
- `curriculum.run_env()` for persistent environment tasks
