# Task 01 — Repository Scaffold

**Type:** Agent task  
**Prerequisites:** Task 00 complete — repo name, licensor name, and branch name decided.  
**Blocks:** All subsequent tasks.

---

## Objective

Create the complete folder structure and all non-code files required before the repository goes public. No Python source code. No CI workflows (those are Task 11). This task is purely structure, licenses, and human-readable docs.

---

## Context

See `PLANNING/ai-curriculum-hosting-licensing.md` for the full rationale on each decision. Key constraints:

- Three separate licenses apply to three distinct parts of the codebase. They must all be in place from the first public commit.
- The BUSL-1.1 change date must be filled in (4 years from public release). Use a placeholder `[CHANGE DATE — fill in on first public release]` if the launch date is not yet set.
- The README must open with the `curriculum.run()` example — before any badges, before any description. This is intentional.
- `CONTRIBUTING.md` must link to `CLA.md` prominently and early.
- `examples/mnist_to_fashion.py` is a documentation artifact — it shows the canonical usage pattern. It will not run yet (the library doesn't exist). Include a comment at the top: `# This example requires the curriculumkit package to be installed.`

---

## Deliverables

Exact file list — create all of these:

```
.github/
  PULL_REQUEST_TEMPLATE.md
  workflows/
    .gitkeep
core/
  .gitkeep
adapters/
  .gitkeep
nodes/
  schema.json              # empty object {} — placeholder, filled in Task 02
  vision/
    .gitkeep
sdk/
  .gitkeep
docs/
  mkdocs.yml
  index.md
  getting-started.md
  vision.md                # copy of PLANNING/ai-curriculum-platform.md, lightly formatted for web
examples/
  mnist_to_fashion.py
tests/
  .gitkeep
LICENSE                    # BUSL-1.1 full text with licensor and change date filled in
LICENSE-NODES              # CC-BY-4.0 full text
LICENSE-SDK                # Apache 2.0 full text
BUSL-FAQ.md
CLA.md
CONTRIBUTING.md
README.md
pyproject.toml             # minimal — name, version=0.1.0-dev, no dependencies yet
.gitignore                 # Python standard + .venv, __pycache__, *.egg-info, dist/, .pytest_cache/
```

---

## File Specifications

### `README.md`

Open immediately with the code example — no preamble:

```python
import curriculum

def my_callback(model, stage, metrics):
    if stage == "vision.handwriting.fashion":
        model.add_expert_head()
        model.prune(threshold=0.01)
    return model

curriculum.run(
    [
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
        "vision.classification.cifar10",
        curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion")
    ],
    model=my_model,
    train_ratio=0.8,
    progression_threshold=0.92,
    max_epochs=50,
    auto_advance=True,
    on_stage_complete=my_callback
)
```

Then one short paragraph: what the platform is (curriculum layer for AI training — not a framework, not a dataset repository, not a benchmark suite). Then three links: Getting Started, Node Registry, Contributing.

Nothing else. All detail lives in the docs site.

### `LICENSE` (BUSL-1.1)

Use the official BUSL-1.1 text. Fill in:
- `Licensor:` — use the literal placeholder `[LICENSOR NAME]` (to be filled before public launch)
- `Licensed Work:` — "curriculumkit Core Engine"
- `Change Date:` — use the literal placeholder `[CHANGE DATE — fill in on first public release]`
- `Change License:` — Apache License, Version 2.0
- `Use Limitation:` — "You may not use the Licensed Work for a Commercial Purpose without a separate commercial license from the Licensor."

### `BUSL-FAQ.md`

Short FAQ clarifying commercial vs. non-commercial. Must explicitly address:
- Running experiments for academic publication = allowed
- Using the platform to train models for internal research = allowed
- Building a product or service on top of the engine and charging for it = requires commercial license
- Hosting a managed curriculum service for paying customers = requires commercial license

Without this clarification, researchers will be uncertain and may avoid the platform.

### `CLA.md`

Simple licence-grant CLA (not copyright transfer). Four provisions:
1. Contributor affirms they have the right to make the contribution
2. Contributor grants a perpetual, irrevocable licence to use, distribute, and sublicense their contribution under any licence
3. Contributor understands their contribution may be relicensed in future
4. Contributor retains their own copyright

### `CONTRIBUTING.md`

Sections: Overview, CLA (prominent, with link to CLA.md and mention of CLA bot), How to Publish a Node, How to Write an Adapter, Code Style, Running Tests, Submitting a PR.

### `.github/PULL_REQUEST_TEMPLATE.md`

Include: description field, checklist (tests pass, node schema validates, CLA signed). CLA reminder at the top.

### `docs/mkdocs.yml`

Use Material for MkDocs theme. Navigation structure:

```yaml
nav:
  - Home: index.md
  - Getting Started: getting-started.md
  - Core Concepts:
    - Capability Nodes: concepts/nodes.md
    - Curriculum Engine: concepts/engine.md
    - Progression: concepts/progression.md
    - The Callback: concepts/callback.md
    - module.mix: concepts/mix.md
    - Versioning: concepts/versioning.md
  - Node Registry: nodes/index.md
  - Contributing:
    - Publishing a Node: contributing/nodes.md
    - Writing an Adapter: contributing/adapters.md
    - CLA & Licensing: contributing/cla.md
  - Vision: vision.md
  - Changelog: changelog.md
```

Create placeholder `.md` files for each entry (single-line stub is fine — content comes in Task 10).

### `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.backends.legacy:build"

[project]
name = "curriculumkit"
version = "0.1.0-dev"
description = "Curriculum engine for machine intelligence — standardized learning interfaces for AI training progressions."
readme = "README.md"
license = { file = "LICENSE" }
requires-python = ">=3.10"
```

No dependencies yet. Those are added in Task 03 (adapters) and Task 04 (engine).

The package is `curriculumkit`. Users install it with `pip install curriculumkit` and may alias the import: `import curriculumkit as curriculum`. Examples use the alias throughout.

---

## Acceptance Criteria

- All files in the deliverables list exist
- `git status` shows all files tracked (or staged)
- LICENSE files contain actual license text (not placeholders for the text body — only dates/names may be placeholders)
- README opens with the `curriculum.run()` code example as the very first content
- `CONTRIBUTING.md` mentions CLA within the first 10 lines
- `pyproject.toml` is valid (can be checked with `python -m pip install --dry-run .`)

---

## Do Not

- Write any Python source code in `core/`, `adapters/`, or `sdk/` (use `.gitkeep`)
- Create GitHub Actions workflow files (Task 11)
- Install or configure CLA Assistant bot (requires GitHub account — human step)
- Create any `__init__.py` files yet
