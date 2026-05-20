# Task 00 — Prerequisites (Human Decisions)

**Type:** Decision log — fill in before any agent tasks begin.  
**Blocks:** All subsequent tasks.

---

## Decisions Required

These must be resolved before Task 01 can run. Record the decisions here once made.

---

### Repository & Package Name

| Decision | Options (in order of preference) | Chosen |
|----------|----------------------------------|--------|
| GitHub repo name | `curriculumkit`, `ai-curriculum`, `curriculum-engine`, `capgraph` | ________ |
| Python package name (PyPI) | Match repo name; `curriculum` is taken | ________ |
| Import name | e.g. `import curriculumkit as curriculum` | ________ |

### GitHub

| Decision | Notes | Chosen |
|----------|-------|--------|
| GitHub username or org | Under personal account or new org? | ________ |
| Default branch name | Rename `master` → `main` before going public | `main` |

### Domain

| Decision | Options | Chosen |
|----------|---------|--------|
| Custom domain | `curriculumkit.dev`, `aicurriculum.dev`, `capgraph.io` | ________ |

### Licensing

| Decision | Notes | Chosen |
|----------|-------|--------|
| Licensor name | Individual name or entity (company/org) for LICENSE files | ________ |
| BUSL change date | 4 years from public release date. Leave blank until launch date is known, then fill in. | ________ |

### Framework scope for v1

| Decision | Options | Chosen |
|----------|---------|--------|
| Default training backend | PyTorch-first with `trainer=` override hook (recommended), or framework-agnostic from day one | ________ |

---

## Branch Rename

Before Task 01 runs:

```bash
git branch -m master main
```

If a GitHub remote already exists:

```bash
git push origin -u main
git push origin --delete master
```

Then update the default branch in GitHub repo settings.

---

## Completion Checklist

- [ ] All decisions above filled in
- [ ] Branch renamed to `main`
- [ ] Domain registered (can proceed without, but do it before going public)
