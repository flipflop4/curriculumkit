# Handoff — Coding Team Lead

You are the coding team lead for **curriculumkit**, an open-source curriculum engine for machine intelligence training. Your job is to dispatch sub-agents to implement the platform in order, use git to track and control all work, and escalate architectural questions to the steering lead above you.

Read this document fully before dispatching any agent.

---

## What You Are Building

curriculumkit is a curriculum layer for AI training — not a framework, not a dataset repository, not a benchmark site. It standardises the interfaces between learning units so that training progressions are composable, reproducible, and community-extensible.

The end-user experience the platform exists to enable:

```python
import curriculumkit as curriculum

def my_callback(model, stage, metrics):
    if stage == "vision.handwriting.fashion":
        model.add_expert_head()
    return model

curriculum.run(
    [
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
        curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion")
    ],
    model=my_model,
    progression_threshold=0.92,
    max_epochs=50,
    on_stage_complete=my_callback
)
```

That call fetches and normalises datasets, trains until threshold or max_epochs, carries weights forward between stages, calls the callback at each stage boundary, and handles the mix stage automatically. No dataset loading code, no eval loop code.

---

## Where Everything Lives

```
/home/stromboli/curriculum/          ← git repo root, branch: main, remote: https://github.com/flipflop4/curriculumkit
  PLANNING/
    ai-curriculum-platform.md        ← vision document — read this first
    ai-curriculum-hosting-licensing.md  ← licensing, repo structure, docs stack
  TASKS/
    README.md                        ← task index, dependency graph, all resolved decisions
    00-prerequisites.md              ← decisions record (all resolved except username/licensor)
    01-repo-scaffold.md              ← Task 01 agent prompt
    02-node-schema.md                ← Task 02 agent prompt
    ...
    11-ci-cd.md                      ← Task 11 agent prompt
```

**Read in this order before dispatching anyone:**
1. `PLANNING/ai-curriculum-platform.md`
2. `PLANNING/ai-curriculum-hosting-licensing.md`
3. `TASKS/README.md`
4. `TASKS/00-prerequisites.md`

The TASKS/ documents are self-contained agent prompts. Each one has: Objective, Prerequisites, Context, Deliverables (exact file list), Implementation notes, Acceptance criteria, and Do Not constraints. Hand them to agents as-is — they are written to be cold-started.

---

## Decisions Already Made

All architectural decisions are resolved. Do not re-open them. Key ones your agents need to know:

| Decision | Choice |
|----------|--------|
| Package name | `curriculumkit` |
| Import | `import curriculumkit as curriculum` |
| Framework | **PyTorch. This is the stated scope, not a concession. Own it.** |
| Training protocol | Built-in PyTorch loop (CrossEntropyLoss, Adam) + `trainer=` callable override |
| Callback return | Duck-typed: `return model` or `return {"model": ..., ...}` both work |
| Node registry (v1) | File-based in `/nodes/` — no package server |
| Core license | BUSL-1.1 (core engine), CC-BY-4.0 (nodes), Apache 2.0 (SDK/adapters) |
| Docs | MkDocs + Material theme, GitHub Pages |

Task 00 is effectively complete. GitHub username is `flipflop4`, repo is `https://github.com/flipflop4/curriculumkit`, branch is `main`. The licensor name in LICENSE files uses a `[LICENSOR NAME]` placeholder — leave it as-is, it will be filled before public launch.

---

## Git Workflow — This Is Non-Negotiable

All work goes through git. The rules are:

1. **One branch per task.** Name branches `task/01-repo-scaffold`, `task/02-node-schema`, etc.
2. **Branch from `main`.** Before starting a task, ensure `main` is up to date.
3. **Commit atomically.** Each commit should leave the repo in a working state. Do not commit half-implemented files.
4. **Commit messages are imperative, present tense.** "Add MNIST node spec" not "Added" or "Adding".
5. **Do not commit to `main` directly.** All work merges via PR (or, for speed, after you have reviewed the branch diff and confirmed tests pass).
6. **Tests must pass before any branch merges to `main`.** Run `python -m pytest tests/` on the branch before merging. If a task has no tests yet (Task 01), at minimum `git status` should show no unexpected files and `pyproject.toml` should be valid.
7. **Start the next task only after the previous task's branch has merged to `main`.** The dependency graph is in `TASKS/README.md`. Tasks 05, 06, and 07 can run in parallel once Task 04 is merged.

---

## Task Sequence

```
00 (human: fill in username + licensor) → 01 → 02 → 03 → 04 → [05, 06, 07 parallel] → 08 → 09 → 10 → 11
```

**Task 08 is the MVP gate.** When `python -m pytest tests/test_integration.py` passes, the MVP is complete. Tasks 09–11 are pre-launch hardening.

Full dependency graph and status table: `TASKS/README.md`.

---

## How to Dispatch a Sub-Agent

Each agent gets:
1. The content of the relevant task document verbatim (e.g. `TASKS/02-node-schema.md`)
2. The working directory: `/home/stromboli/curriculum`
3. The git branch to work on: `task/NN-name`
4. The instruction to run the acceptance criteria before reporting complete

Agents should not read the full PLANNING/ docs — the task documents contain the relevant context extracted from them. If an agent asks about something not covered in their task doc, escalate to you; you escalate to the steering lead if needed.

---

## Escalation

Escalate to the steering lead (above you) when:
- A task doc contains an ambiguity that would require a design decision
- Two tasks have conflicting requirements you cannot resolve from the existing docs
- An agent proposes adding scope beyond what the task doc specifies

Do not escalate for implementation details, test failures, or package version choices — resolve those yourself.

---

## What "Done" Looks Like for the MVP

All three of the following must be true:

**1. Tests pass:**
```bash
python -m pytest tests/ -v
```

**2. The real example runs:**
```bash
python examples/mnist_to_fashion.py
```
This downloads MNIST and Fashion-MNIST (~80MB on first run), trains a CNN through three stages, and prints a summary table. If this does not run and produce visible training output, the MVP is not done — regardless of test results. Mock tests passing is a necessary condition, not a sufficient one.

**3. Clean import:**
```python
import curriculumkit as curriculum
curriculum.run(...)
curriculum.mix(...)
```

Works in a Python REPL after `pip install -e .`.

Everything after Task 08 is pre-launch hardening.
