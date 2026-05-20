# AI Curriculum Platform — Hosting & Licensing Guide

---

## Overview

This document covers the practical setup of the platform's public presence: the GitHub repository, the documentation website, and the licensing structure. These decisions are interdependent — the license affects what goes in the repo, the repo structure affects how the website is generated, and the CLA affects what community contributions you can legally accept.

Make these decisions before the repo goes public. Changing them after external contributors appear is painful.

---

## GitHub Repository

### Visibility

Public from day one. The open nature is a feature — it signals infrastructure rather than product, enables contributor trust, and makes reproducibility claims credible. A private repo signals something to sell. A public repo signals something to build on.

### Repository Name

Choose something that reads as infrastructure, not a product. Avoid names that imply a specific modality or use case. Options in roughly descending order of preference:

- `curriculumkit`
- `ai-curriculum`
- `curriculum-engine`
- `capgraph` (short for capability graph — more distinctive, less literal)

Whatever you choose, register the matching domain name at the same time even if you don't use it immediately.

### Initial Folder Structure

```
/
├── .github/
│   ├── workflows/          # CI, automated tests, CLA bot
│   └── PULL_REQUEST_TEMPLATE.md
├── core/                   # engine, progression logic, callback interface
├── adapters/               # dataset adapters (torchvision, HuggingFace, etc.)
├── nodes/                  # published capability node specs (JSON)
│   └── vision/
│       ├── handwriting.mnist.json
│       └── handwriting.fashion.json
├── sdk/                    # contributor toolkit for publishing new nodes
├── docs/                   # documentation source (MkDocs)
│   ├── mkdocs.yml
│   ├── index.md
│   ├── vision.md
│   ├── getting-started.md
│   └── nodes/              # auto-generated node registry pages
├── examples/
│   └── mnist_to_fashion.py
├── tests/
├── LICENSE                 # BUSL-1.1 (core engine)
├── LICENSE-NODES           # CC-BY-4.0 (node specs)
├── LICENSE-SDK             # Apache 2.0 (SDK and adapters)
├── CONTRIBUTING.md
├── CLA.md
└── README.md
```

### README

The README is the front door. It should open with the `curriculum.run()` example from the foundation doc — before any explanation, before any badges, before anything else. Then one short paragraph describing what the platform is. Then three links: Getting Started, Node Registry, Contributing.

Nothing else. All detail lives in the docs site.

---

## Licensing

You have three distinct things that need different licenses because they serve different audiences with different needs.

---

### 1. Core Engine — Business Source License 1.1 (BUSL-1.1)

**What it covers:** The curriculum engine, progression logic, callback interface, evaluation runner, and anything else in `/core/`.

**What it allows:** Free use for non-commercial purposes, research, education, and personal projects. Contributors can read, modify, and distribute the source. The restriction is commercial deployment — anyone running this as part of a paid product or service needs a commercial license from you.

**The conversion clause:** BUSL-1.1 requires you to specify a date at which the license automatically converts to a fully open source license. Specify **Apache 2.0** as the target license (it's the most trusted in the ML ecosystem). For the conversion date, choose **4 years from the date of first public release**. This is the HashiCorp precedent and gives you enough runway to build a sustainable model without appearing hostile to the research community.

The BUSL preamble in your LICENSE file should read something like:

```
Business Source License 1.1

Licensor: [Your Name or Entity]
Licensed Work: AI Curriculum Platform Core Engine
Change Date: [4 years from public release date — fill in on launch]
Change License: Apache License, Version 2.0

Use Limitation: You may not use the Licensed Work for a
Commercial Purpose without a separate commercial license
from the Licensor.
```

**What "Commercial Purpose" means** needs to be explicit. Add a BUSL-FAQ.md or an addendum that clarifies:
- Running experiments for academic publication = allowed
- Using the platform to train models for internal research = allowed
- Building a product or service on top of the engine and charging for it = requires commercial license
- Hosting a managed curriculum service for paying customers = requires commercial license

Without this clarification, researchers will be uncertain and may avoid the platform.

---

### 2. Node Specs — Creative Commons Attribution 4.0 (CC-BY-4.0)

**What it covers:** Everything in `/nodes/` — the JSON capability node specs.

**What it allows:** Anyone can use, copy, adapt, and redistribute the node specs, including commercially, as long as they credit the platform. This is intentionally permissive — nodes are a knowledge commons and should flow as freely as possible.

**Why not MIT or Apache?** Those are software licenses. Nodes are structured data, not code. CC-BY-4.0 is the correct license for data and knowledge artifacts and is widely understood in the research community.

**Note on underlying datasets:** The node specs reference datasets (MNIST, Fashion-MNIST, CIFAR-10) that you do not own. The license on the node specs covers only the spec itself — the schema, the adapter reference, the evaluation contract — not the underlying data. Each node spec should include a `dataset_license` field that references the license of the original dataset so users know what they're working with:

```json
{
  "id": "vision.handwriting.mnist",
  "version": "1.0.0",
  "dataset_license": "CC-BY-SA-3.0",
  "dataset_source": "http://yann.lecun.com/exdb/mnist/"
}
```

---

### 3. SDK and Adapters — Apache License 2.0

**What it covers:** Everything in `/sdk/` and `/adapters/`.

**What it allows:** Fully permissive. Anyone can use, modify, and distribute, including in commercial products, with no restrictions beyond attribution and license notice. Patent protection is included.

**Why Apache and not MIT?** Apache 2.0 includes an explicit patent grant. In the ML tooling space, where large organisations are potential users, patent clarity matters. MIT does not provide this. The difference is small in practice but Apache 2.0 is the safer choice and is equally trusted.

---

### License Summary Table

| Component | Location | License | Commercial Use |
|-----------|----------|---------|----------------|
| Core engine | `/core/` | BUSL-1.1 | Requires commercial license |
| Node specs | `/nodes/` | CC-BY-4.0 | Allowed with attribution |
| SDK & adapters | `/sdk/`, `/adapters/` | Apache 2.0 | Allowed |
| Examples | `/examples/` | Apache 2.0 | Allowed |
| Documentation | `/docs/` | CC-BY-4.0 | Allowed with attribution |

---

## Contributor License Agreement (CLA)

A CLA is not optional if you want to maintain licensing flexibility. Without one, every external contributor retains copyright over their contribution, which means you cannot relicense, dual-license, or sublicense community contributions later without tracking down every contributor individually. At scale that becomes impossible.

### What the CLA should say

Keep it simple. The key provisions are:

- The contributor affirms they have the right to make the contribution
- The contributor grants you a perpetual, irrevocable licence to use, distribute, and sublicense their contribution under any licence
- The contributor understands their contribution may be relicensed in the future
- The contributor retains their own copyright (you are not asking for copyright transfer, only a licence)

Copyright transfer CLAs (like the old-style FSF CLA) are off-putting to contributors. A licence-grant CLA is friendlier and legally sufficient for your purposes.

### Implementation

Use **CLA Assistant** (cla-assistant.io) — it's free, integrates directly with GitHub, and handles the CLA signature as part of the PR process. When a contributor opens their first PR, a bot comments asking them to sign the CLA via a one-click GitHub OAuth flow. The signature is recorded and future PRs from that contributor proceed without interruption.

Setup steps:
1. Write your CLA text and store it in `CLA.md` in the repo root
2. Create a free account at cla-assistant.io
3. Connect it to your repository
4. Add the CLA bot to your GitHub Actions workflow

The CLA should be linked prominently in `CONTRIBUTING.md` so contributors know it exists before they invest time in a PR.

---

## Documentation Website

### Stack

**MkDocs** with the **Material for MkDocs** theme. This is the right choice for v1 because:

- Configuration is a single `mkdocs.yml` file
- Content is plain Markdown — same format as the foundation and this doc
- Material theme is polished, has good search, code highlighting, and navigation out of the box
- GitHub Pages deployment is one command or one GitHub Action
- The ML and open source communities are familiar with it (FastAPI, Pydantic, and many others use it)

Install:
```bash
pip install mkdocs-material
```

Initialise:
```bash
mkdocs new .
```

Deploy to GitHub Pages:
```bash
mkdocs gh-deploy
```

Or automate with a GitHub Action that deploys on every push to main.

### Site Structure

```
Home                    # What it is + curriculum.run() example
Getting Started         # MNIST→Fashion walkthrough end to end
Core Concepts
  ├── Capability Nodes
  ├── Curriculum Engine
  ├── Progression & Thresholds
  ├── The Callback
  ├── module.mix
  └── Versioning
Node Registry           # One page per node, generated from JSON specs
  ├── vision/
  │   ├── handwriting.mnist
  │   └── handwriting.fashion
  └── (grows with community contributions)
Contributing
  ├── Publishing a Node
  ├── Writing an Adapter
  └── CLA & Licensing
Vision                  # The foundation doc, lightly edited for web
Changelog
```

### Node Registry Pages

These should be generated automatically from the JSON node specs rather than written by hand. A simple MkDocs plugin or pre-build script reads each `.json` file in `/nodes/` and renders a page with:

- Node ID and version
- Modality and task type
- Input and output schema
- Prerequisites (linked to their own pages)
- Evaluation contract
- Dataset source and license
- Example usage
- Version history

This means adding a node to the registry is just adding a JSON file — no manual documentation step required. That keeps the contributor barrier low.

### Custom Domain

Register a domain before the repo goes public. Point it at GitHub Pages via a CNAME record. Options:

- `curriculumkit.dev`
- `aicurriculum.dev`
- `capgraph.io`

The `.dev` TLD is well-regarded in the developer community and forces HTTPS by default. The `.io` TLD is familiar in the ML space. Either works. Check availability and register whichever matches your repo name choice.

GitHub Pages custom domain setup requires adding a `CNAME` file to the repo root containing your domain name, and a CNAME DNS record at your registrar pointing to `<username>.github.io`.

---

## Pre-Launch Checklist

Before making the repository public:

- [ ] Repository name decided and domain registered
- [ ] Folder structure created with placeholder files
- [ ] Three LICENSE files in place (BUSL-1.1, CC-BY-4.0, Apache 2.0)
- [ ] BUSL conversion date filled in (4 years from today's date)
- [ ] BUSL-FAQ.md written clarifying commercial vs non-commercial use
- [ ] CLA.md written and CLA Assistant configured
- [ ] CONTRIBUTING.md written with CLA link prominent
- [ ] README written — opens with curriculum.run() example
- [ ] MkDocs site initialised with Material theme
- [ ] Getting Started page written (MNIST→Fashion walkthrough)
- [ ] Vision page added (foundation doc)
- [ ] GitHub Pages configured and site resolving at custom domain
- [ ] Two canonical node specs committed (mnist and fashion)
- [ ] GitHub Actions workflow for automated docs deployment
- [ ] PULL_REQUEST_TEMPLATE.md with CLA reminder

Do not rush the license files. Everything else can be iterated in public. The licenses are much harder to change after external contributors appear.
