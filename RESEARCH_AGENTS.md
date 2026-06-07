# Research Agent Orientation

This repo is `curriculumkit`: a curriculum layer for AI training. Research
agents may experiment creatively with learner architectures, routers,
curriculum order, probes, and diagnostics, but the core project boundary still
matters.

## Mission

Use curriculumkit to investigate how curriculum structure affects learning.
Good research work here produces evidence about nodes, sequencing, transfer,
forgetting, routing, consolidation, or learner interfaces.

The goal is not to turn curriculumkit into a model framework. The stable core
remains the curriculum layer: nodes, adapters, progression, evaluation, traces,
checkpoint/state handling, SDK tooling, and stage-binding interfaces.

## First Read

Before starting a research pass, read:

1. `AGENTS.md` - branch-specific repo rules.
2. `README.md` - project thesis and install flow.
3. `docs/concepts/stage-binding.md` - how models adapt to nodes.
4. `docs/components/learner-components.md` - optional learner baselines.
5. `my_experiments/README.md` if it exists - local research log.

If a task mentions a specific node, adapter, example, or task file, read that
file before editing.

## Working Areas

Use these layers deliberately:

- `my_experiments/` - ignored sandbox for exploratory scripts, result JSON,
  notebooks, temporary probes, and research notes.
- `components/` - tracked optional learner components that are reusable across
  experiments. These are not core engine behavior.
- `examples/` - tracked runnable examples that demonstrate a polished workflow.
- `nodes/` and `adapters/` - tracked curriculum surface. Add nodes/adapters
  only when the dataset/procedural task is useful beyond one experiment.
- `core/` - curriculum engine internals. Do not change this for research
  convenience unless the user explicitly asks for an engine feature.

## Promotion Rules

Start in `my_experiments/`. Promote only when the idea is useful outside one
script.

Promote to `components/` when:

- the model, router, diagnostic, or helper is reusable;
- the API is small and does not hide curriculumkit's stage-binding contract;
- there are focused tests;
- docs explain that it is optional learner code, not engine policy.

Promote to `examples/` when:

- the experiment has a clean, bounded command;
- it runs without special local files;
- outputs are easy to interpret;
- it demonstrates curriculumkit usage rather than only model code.

Promote to `nodes/` or `adapters/` when:

- the task expresses a reusable curriculum pressure;
- the node metadata is complete;
- the adapter is deterministic and tested;
- generated node docs are updated.

Keep negative results. A failed scaffold or architecture can still be valuable
if it narrows the hypothesis.

## Evidence Standard

Do not describe something as validated unless it actually ran.

Prefer small, controlled comparisons:

- cold vs scaffolded curriculum;
- shared vs private representation;
- with vs without a router or callback;
- one node at a time before broad sweeps;
- multiple seeds when making transfer claims.

When reporting results, include:

- command or script used;
- conditions compared;
- seed count;
- target metric;
- mean and spread when available;
- any important caveat, such as CPU-only run or low epoch budget.

Avoid overclaiming. Say "probe", "smoke", "suggests", or "hypothesis" when
that is the actual evidential status.

## GPU and Downloads

This machine may have GPU access, but sandboxed commands may not see CUDA. If a
CUDA command fails because `torch.cuda.is_available()` is false or another
sandbox limitation appears likely, rerun the exact important command with
escalation for user approval.

Dataset-backed commands may download data. Use `/mnt/e/datasets` via the saved
curriculumkit config. Do not run download-heavy checks casually; prefer
synthetic or already-cached data until a dataset-backed run is justified.

## Validation Ladder

Use the lightest validation that proves the change:

```bash
.venv/bin/python -m py_compile path/to/file.py
.venv/bin/python -m pytest -q tests/test_relevant_file.py
.venv/bin/python examples/relevant_example.py --device cpu --small-options
.venv/bin/python -m ruff check components examples tests
.venv/bin/mkdocs build --strict -f docs/mkdocs.yml
git diff --check
```

If you add or change a node, also run:

```bash
.venv/bin/python scripts/generate_node_docs.py
```

Do not commit or preserve generated `site/` output. If `mkdocs build` writes
site files into the worktree, clean those generated files before handing back.

## Boundaries

- Do not add AI-agent metadata directories inside the repo.
- Do not commit datasets, checkpoints, traces, generated site output, or result
  dumps.
- Do not move exploratory code into `core/` just because it is useful.
- Do not silently replace curriculum-layer work with model-framework design.
- Do not assume optional dependencies are installed.
- Do not hide important choices inside callbacks when a node, adapter, or
  explicit component is the clearer abstraction.

## Research Log Hygiene

For exploratory work, keep a short local note in `my_experiments/README*.md` or
another ignored research log:

- question;
- command;
- result summary;
- interpretation;
- next hypothesis.

This keeps future agents from rerunning expensive or uninformative probes and
helps decide what deserves promotion.
