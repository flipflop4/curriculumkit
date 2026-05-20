# Task 00 — Prerequisites (Human Decisions)

**Type:** Decision log — fill in before any agent tasks begin.  
**Blocks:** All subsequent tasks.

---

## Decisions — RESOLVED

All decisions below were made on 2026-05-20 and are reflected in Tasks 01–11.

---

### Repository & Package Name

| Decision | Chosen |
|----------|--------|
| GitHub repo name | `curriculumkit` |
| Python package name (PyPI) | `curriculumkit` |
| Import name | `import curriculumkit` (aliased to `curriculum` in examples: `import curriculumkit as curriculum`) |

### GitHub

| Decision | Chosen |
|----------|--------|
| GitHub username or org | ________ ← still needed before Task 01 runs |
| Default branch name | `main` (rename `master` → `main` before Task 01) |

### Domain

| Decision | Chosen |
|----------|--------|
| Custom domain | `curriculumkit.dev` ← register before going public |

### Licensing

| Decision | Chosen |
|----------|--------|
| Licensor name | ________ ← still needed before Task 01 runs |
| BUSL change date | Leave as `[CHANGE DATE — fill in on first public release]` until launch date is set |

### Framework scope for v1

| Decision | Chosen |
|----------|--------|
| Default training backend | **PyTorch. This is not a concession — it is the stated v1 scope.** The `trainer=` override hook exists for user customisation, not for framework abstraction. Document it as PyTorch-first everywhere. |

### Callback return type

| Decision | Chosen |
|----------|--------|
| Callback return | Duck-typed: accepts `return model` or `return {"model": ..., ...}`. Both are first-class. The engine checks type and unpacks accordingly. |

### Node versioning (v1)

| Decision | Chosen |
|----------|--------|
| Registry mechanism | File-based. Nodes live in `/nodes/**/*.json`. Version pinning resolves to local files. No package server in MVP. |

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

- [ ] GitHub username/org filled in above
- [ ] Licensor name filled in above
- [ ] Branch renamed to `main` (`git branch -m master main`)
- [ ] Domain registered (`curriculumkit.dev`) — can proceed without, but do it before going public
