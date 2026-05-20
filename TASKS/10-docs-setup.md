# Task 10 — Documentation Site

**Type:** Agent task  
**Prerequisites:** Task 09 complete — full MVP and SDK working.  
**Blocks:** Task 11 (CI/CD, which automates docs deployment).

---

## Objective

Set up the MkDocs documentation site with Material theme, write the key content pages, and implement automatic node registry page generation from the JSON node specs.

---

## Context

From `PLANNING/ai-curriculum-hosting-licensing.md`:

> MkDocs with Material for MkDocs is the right choice for v1.  
> The ML and open source communities are familiar with it.

The docs site serves two audiences simultaneously:
- **Users:** Getting started, Core Concepts, Node Registry
- **Contributors:** How to publish a node, how to write an adapter, CLA

The Node Registry pages are the most important structural feature — they must be generated automatically from JSON, not written by hand. This is the mechanism that keeps contributor friction low: add a JSON file, get a docs page automatically.

---

## Deliverables

```
docs/
  mkdocs.yml               # Complete config with nav, theme, plugins
  index.md                 # Home page — opens with curriculum.run() example
  getting-started.md       # MNIST→Fashion walkthrough (complete, step by step)
  vision.md                # Foundation doc (adapted from PLANNING/ai-curriculum-platform.md)
  changelog.md             # Initial entry for v0.1.0-dev
  concepts/
    nodes.md
    engine.md
    progression.md
    callback.md
    mix.md
    versioning.md
  nodes/
    index.md               # Node registry index (auto-generated from JSON)
    vision/
      handwriting.mnist.md # Generated from nodes/vision/handwriting.mnist.json
      handwriting.fashion.md
  contributing/
    nodes.md               # How to publish a node (SDK walkthrough)
    adapters.md            # How to write an adapter
    cla.md                 # CLA and licensing explained
scripts/
  generate_node_docs.py    # Pre-build script: JSON → Markdown node pages
```

---

## File Specifications

### `docs/mkdocs.yml`

```yaml
site_name: curriculumkit  # or whatever the package name is from Task 00
site_description: Curriculum engine for machine intelligence
repo_url: https://github.com/<username>/<repo>
repo_name: <username>/<repo>

theme:
  name: material
  palette:
    - scheme: slate
      primary: indigo
      accent: indigo
      toggle:
        icon: material/brightness-4
        name: Switch to light mode
    - scheme: default
      primary: indigo
      accent: indigo
      toggle:
        icon: material/brightness-7
        name: Switch to dark mode
  features:
    - navigation.tabs
    - navigation.sections
    - navigation.expand
    - search.highlight
    - content.code.copy

markdown_extensions:
  - pymdownx.highlight:
      anchor_linenums: true
  - pymdownx.superfences
  - pymdownx.tabbed:
      alternate_style: true
  - admonition
  - tables

nav:
  - Home: index.md
  - Getting Started: getting-started.md
  - Core Concepts:
    - Capability Nodes: concepts/nodes.md
    - Curriculum Engine: concepts/engine.md
    - Progression & Thresholds: concepts/progression.md
    - The Callback: concepts/callback.md
    - module.mix: concepts/mix.md
    - Versioning: concepts/versioning.md
  - Node Registry:
    - All Nodes: nodes/index.md
    - vision/handwriting.mnist: nodes/vision/handwriting.mnist.md
    - vision/handwriting.fashion: nodes/vision/handwriting.fashion.md
  - Contributing:
    - Publishing a Node: contributing/nodes.md
    - Writing an Adapter: contributing/adapters.md
    - CLA & Licensing: contributing/cla.md
  - Vision: vision.md
  - Changelog: changelog.md

plugins:
  - search
```

### `docs/index.md`

Open with the `curriculum.run()` example — verbatim from the README, with syntax highlighting. Then one paragraph: what it is, what it is not. Then a "Quick Start" box pointing to Getting Started. Then a "Node Registry" teaser with a link.

### `docs/getting-started.md`

A complete step-by-step walkthrough:
1. Installation (`pip install curriculumkit`)
2. Define a simple model (a minimal CNN in PyTorch — provide the code)
3. Run the two-stage MNIST→Fashion curriculum with no callback
4. Observe stage results
5. Add a callback that logs metrics
6. Run the three-stage version with module.mix

Each step includes runnable code. This is the document that converts a first-time visitor into a user.

### `scripts/generate_node_docs.py`

A pre-build script that reads all `nodes/**/*.json` files and generates a Markdown page for each. Run before `mkdocs build`.

Generated page structure for each node:

```markdown
# vision.handwriting.mnist

**Version:** 1.0.0  
**Modality:** vision  
**Task:** classification  
**Difficulty:** 0.15 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.mnist` |
| License | CC-BY-SA-3.0 |
| Source | [yann.lecun.com/exdb/mnist](http://yann.lecun.com/exdb/mnist/) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[1, 28, 28]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.92 |

## Prerequisites

None

## Competencies

**Requires:** (none)  
**Grants:** vision.handwriting.recognition

## Usage

\`\`\`python
curriculum.run(["vision.handwriting.mnist"], model=my_model, max_epochs=50)
\`\`\`
```

Also update `docs/nodes/index.md` with a table of all nodes: ID, version, modality, task, difficulty.

### `docs/mkdocs.yml` pre-build hook

Add a `hooks:` section or document how to run `python scripts/generate_node_docs.py` before `mkdocs build` / `mkdocs serve`. The CI workflow (Task 11) will call this script before building.

---

## Content Guidelines

- **No emojis** in doc content.
- **No marketing language.** Describe what things do, not how great they are.
- **Code examples are the primary explanation.** Prose explains the why; code shows the what.
- The Vision page (`vision.md`) is an lightly edited version of `PLANNING/ai-curriculum-platform.md` — clean up any planning-doc language ("this will eventually...", "post-MVP") for a published context, but preserve the design thinking.

---

## Installation (local preview)

```bash
pip install mkdocs-material
python scripts/generate_node_docs.py
mkdocs serve
```

Document this in `CONTRIBUTING.md` under "Running the docs locally."

---

## Acceptance Criteria

- `mkdocs build` completes without errors
- `mkdocs serve` serves the site at `localhost:8000`
- `docs/nodes/vision/handwriting.mnist.md` exists and is generated (not hand-written)
- `docs/nodes/vision/handwriting.fashion.md` exists and is generated
- `docs/nodes/index.md` lists both canonical nodes in a table
- `getting-started.md` contains runnable code (syntactically correct Python)

---

## Do Not

- Write node registry pages by hand — they must be generated
- Add JavaScript beyond what Material theme provides
- Create a custom MkDocs plugin — a pre-build script is sufficient
- Set up GitHub Pages deployment here (that is Task 11)
