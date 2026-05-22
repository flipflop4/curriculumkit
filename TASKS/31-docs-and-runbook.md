# Task 31 — Docs, AGENTS.md, Runbook Refresh

**Status:** ⬜ pending
**Wave:** G (last)
**Prerequisites:** Tasks 25–30 complete and merged in-tree.

## Goal

Bring user-facing documentation, the agent orientation map, and the
local runbook in line with the expanded taxonomy, new nodes, and
consolidation library.

## Required Changes

### 1. `AGENTS.md`

- Update **Architecture / Important directories** to include any new
  top-level directories from Tasks 25–30 (`core/consolidation.py`,
  `adapters/synthetic_adapter.py`, etc).
- Update **Public Surface** to add: `curriculumkit.consolidation.*`,
  `curriculumkit.spiral`, `curriculumkit.interleave`.
- Update **Common Change Patterns**:
  - Adding a synthetic adapter.
  - Adding a consolidation callback.
  - Adding a structural-stress node (pressures + holdouts).
- Update **Current Known Deferred Items** — point to remaining gaps
  (lip-reading, browser-tool, expert-spawning research).

### 2. `docs/concepts/nodes.md`

Authoritative taxonomy reference:

- Six categories (perceptual / motor / cognitive / structural / social
  / self_modification) with one-line definitions.
- Six developmental phases.
- The eleven modality values now supported.
- Cross-link each category to its representative nodes.

### 3. New page `docs/concepts/curriculum-phases.md`

Walks through the Phase 1 → Phase 6 progression with example
`curriculumkit.run([...])` snippets. Add to `mkdocs.yml` nav.

### 4. Regenerate node docs

```bash
.venv/bin/python scripts/generate_node_docs.py
```

Include the regenerated files in the diff.

### 5. `docs/contributing/dataset-runbook.md`

- Multimodal commands (Flickr30k, UCF101) and their disk-size
  warnings.
- Tool-use commands (none heavy; document anyway for completeness).
- Cleanup recommendations using `cleanup_datasets="after_run"`.

### 6. `RUNBOOK.local.md` (this repo)

This is the **user-runnable** local runbook (no agent runs heavy
commands). Add a "Phase-3 enhancements smoke list" section with:

```bash
# Wave A — schema sanity
.venv/bin/python -m pytest -q tests/test_node_loader.py
.venv/bin/python -m pytest -q tests/test_mix.py

# Wave B — synthetic cognitive nodes (no downloads)
.venv/bin/python -m pytest -q tests/test_synthetic_adapter.py
.venv/bin/curriculumkit-sdk run cognitive.arithmetic.basic --epochs 1 --device cpu

# Wave C — scheduling
.venv/bin/python -m pytest -q tests/test_scheduler.py tests/test_novelty.py

# Wave D — consolidation
.venv/bin/python -m pytest -q tests/test_consolidation.py

# Wave E — multimodal (downloads ~4GB / ~7GB; opt-in)
pip install -e ".[multimodal]"
.venv/bin/curriculumkit-sdk run multimodal.caption.flickr30k --epochs 1 --device cpu

# Wave F — tool-use
.venv/bin/python -m pytest -q tests/test_tooluse_adapter.py
.venv/bin/curriculumkit-sdk run tooluse.calculator.v1 --epochs 1 --device cpu
```

### 7. TASKS/README.md

Update the task table: mark 25–31 ✅. Append a "Phase 3 enhancement
wave" section above the existing table summarising what landed.

## Acceptance

```bash
.venv/bin/mkdocs build --strict -f docs/mkdocs.yml
.venv/bin/python -m ruff check adapters core curriculumkit sdk tests scripts
.venv/bin/python -m pytest -q tests/
```

## Out of Scope

- Anything that requires running the heavy downloads — the user runs
  those from `RUNBOOK.local.md`.
