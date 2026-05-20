# Task 11 — CI/CD & GitHub Actions

**Type:** Agent task  
**Prerequisites:** Tasks 01–10 complete.  
**Blocks:** Nothing — this is the final task before public launch.

---

## Objective

Set up GitHub Actions workflows for:
1. Automated test suite on every PR and push to `main`
2. Automated documentation deployment to GitHub Pages on every push to `main`
3. CLA bot integration (workflow only — the cla-assistant.io account setup is a human step)

---

## Context

From `PLANNING/ai-curriculum-hosting-licensing.md`:

> GitHub Pages deployment is one command or one GitHub Action.  
> Automate with a GitHub Action that deploys on every push to main.

The CI pipeline is the trust signal. A green badge on the README tells potential contributors that the project is actively maintained. A failing badge on a PR tells contributors their change broke something. Both are more important than the actual test output.

---

## Deliverables

```
.github/
  workflows/
    ci.yml           # Test suite: lint + pytest
    docs.yml         # MkDocs build + GitHub Pages deploy
    cla.yml          # CLA bot workflow
```

---

## File Specifications

### `.github/workflows/ci.yml`

Trigger: push to any branch, pull_request to `main`.

Steps:
1. Checkout
2. Set up Python 3.11
3. Install dependencies: `pip install -e ".[dev]"` (add a `[dev]` extras group)
4. Run `ruff check .` (linter)
5. Run `python -m pytest tests/ -v --tb=short`

Platforms: ubuntu-latest only in v1. No matrix build across Python versions — keep CI fast.

```yaml
name: CI

on:
  push:
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: pip
      - run: pip install -e ".[dev]"
      - run: ruff check .
      - run: python -m pytest tests/ -v --tb=short
```

### `pyproject.toml` additions for dev extras

```toml
[project.optional-dependencies]
dev = [
    "pytest>=7.0",
    "ruff>=0.4",
]
```

Note: `torch` and `torchvision` are in main dependencies but are large. If CI is slow, consider using CPU-only torch: `torch==2.x.x+cpu` via the `--index-url https://download.pytorch.org/whl/cpu` flag in the CI install step. Document this choice in the workflow comment.

### `.github/workflows/docs.yml`

Trigger: push to `main` only.

Steps:
1. Checkout
2. Set up Python 3.11
3. Install: `pip install mkdocs-material`
4. Generate node docs: `python scripts/generate_node_docs.py`
5. Build: `mkdocs build --strict` (fail on warnings)
6. Deploy to GitHub Pages using `actions/deploy-pages` or `mkdocs gh-deploy`

```yaml
name: Deploy Docs

on:
  push:
    branches: [main]

permissions:
  contents: write

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install mkdocs-material
      - run: python scripts/generate_node_docs.py
      - run: mkdocs gh-deploy --force
```

### `.github/workflows/cla.yml`

The CLA Assistant bot workflow. This is a template — the bot is configured at cla-assistant.io (human step), but the workflow must exist for the bot to function.

```yaml
name: CLA Assistant

on:
  issue_comment:
    types: [created]
  pull_request_target:
    types: [opened, closed, synchronize]

permissions:
  pull-requests: write
  statuses: write

jobs:
  cla-assistant:
    runs-on: ubuntu-latest
    steps:
      - uses: contributor-assistant/github-action@v2.6.1
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          PERSONAL_ACCESS_TOKEN: ${{ secrets.PERSONAL_ACCESS_TOKEN }}
        with:
          path-to-signatures: signatures/cla.json
          path-to-document: CLA.md
          branch: main
          allowlist: bot*
```

Add `signatures/cla.json` as an empty JSON array `[]` in the repo. This is where the bot stores signatures.

Add to `CONTRIBUTING.md`: "When you open your first PR, a bot will ask you to sign the CLA. Click the link in the bot comment and sign via GitHub OAuth."

### `.github/PULL_REQUEST_TEMPLATE.md` (update)

Update the template from Task 01 to include the CLA check explicitly now that the workflow exists:

```markdown
## Summary

<!-- What does this PR change and why? -->

## Checklist

- [ ] Tests pass (`python -m pytest tests/`)
- [ ] Linter passes (`ruff check .`)
- [ ] New node specs validate (`curriculum-sdk validate <path>`)
- [ ] CLA signed (bot will prompt if this is your first PR)
```

---

## README badge additions

Add to the top of `README.md`, after the code example:

```markdown
[![CI](https://github.com/flipflop4/curriculumkit/actions/workflows/ci.yml/badge.svg)](https://github.com/flipflop4/curriculumkit/actions/workflows/ci.yml)
[![Docs](https://github.com/flipflop4/curriculumkit/actions/workflows/docs.yml/badge.svg)](https://flipflop4.github.io/curriculumkit/)
```

Replace `<username>` and `<repo>` with values from Task 00.

---

## Acceptance Criteria

- `ci.yml` is valid YAML (check with `python -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml'))"`)
- `docs.yml` is valid YAML
- `cla.yml` is valid YAML
- `signatures/cla.json` exists and contains `[]`
- After pushing to the repo, the CI workflow appears in the GitHub Actions tab (human verification step)
- `mkdocs build --strict` runs without error locally

---

## Human Steps After This Task

These require a GitHub account and cannot be automated by an agent:

1. **Enable GitHub Pages** in repo Settings → Pages → Source: `gh-pages` branch
2. **Configure CLA Assistant** at cla-assistant.io — connect repo, point to `CLA.md`
3. **Add `PERSONAL_ACCESS_TOKEN`** secret in repo Settings → Secrets (needed for CLA bot)
4. **Set custom domain** in Pages settings and add `CNAME` file if domain is registered
5. **Protect the `main` branch**: require CI to pass before merge, require CLA check to pass

---

## Do Not

- Set up deployment to any platform other than GitHub Pages
- Add Docker builds, package publishing to PyPI, or release workflows (post-MVP)
- Install anything beyond the listed dependencies in CI — keep the install step fast
- Skip `--strict` on the docs build — warnings in documentation are bugs
