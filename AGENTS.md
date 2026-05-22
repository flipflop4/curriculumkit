# Agent Orientation Map

This repo is `curriculumkit`: a curriculum layer for AI training. It defines
capability nodes, dataset adapters, progression, metrics, callbacks, traces, and
SDK tooling. It is not a model framework and should not grow model-specific
training policy unless the user explicitly asks for that.

## First Read

Start here before editing:

1. `README.md` - the short product thesis and minimal usage example.
2. `docs/getting-started.md` - the user-facing walkthrough.
3. `docs/concepts/engine.md` - how `curriculum.run()` orchestrates stages.
4. `docs/concepts/nodes.md` - the node contract.
5. `docs/nodes/index.md` - generated registry of available nodes.
6. `docs/contributing/dataset-runbook.md` - commands that may download data.
7. `TASKS/README.md` - implementation waves and task history.

If the task is about a specific task file, read that task file before touching
code.

## Architecture

The main runtime path is:

```text
curriculumkit.run()
  -> core.CurriculumEngine.run()
  -> core.node_loader.load_node()
  -> adapters.registry.get_adapter()
  -> adapter.get_dataloader()
  -> _DefaultTrainer or user trainer
  -> core.evaluation.Evaluator
  -> core.checkpoint / core.trace
```

Important directories:

- `core/` - engine, evaluation, checkpointing, trace logging, scheduler, mix.
- `adapters/` - dataset adapters and transform registry.
- `nodes/` - JSON capability node specs.
- `sdk/` - `curriculumkit-sdk` commands.
- `docs/` - MkDocs source and generated node reference pages.
- `tests/` - mocked/local tests; these should not download datasets.
- `TASKS/` - durable planning and implementation history.

## Public Surface

Use these APIs as compatibility boundaries:

- `curriculumkit.run(stages, model, **kwargs)`
- `curriculumkit.mix(*stage_ids, weights=None, threshold="min")`
- `curriculumkit.list_runs(checkpoint_dir=None)`
- `curriculumkit.register_metric(name, fn)`
- `curriculumkit-sdk new-node`
- `curriculumkit-sdk validate`
- `curriculumkit-sdk check-adapter`
- `curriculumkit-sdk list-nodes`
- `curriculumkit-sdk doctor`
- `curriculumkit-sdk run`
- `curriculumkit-sdk list-runs`
- `curriculumkit-sdk config`

When adding behavior, prefer extending these surfaces deliberately and document
the new option in `docs/`.

## Runtime State

Runtime artifacts live outside the repo:

- Dataset default: configured with `curriculumkit-sdk config`; this machine is
  set to `/mnt/e/datasets`.
- Config file: `~/.curriculum/config.json`.
- Default checkpoints: `~/.curriculum/checkpoints/<run_id>/`.
- Default traces:
  `~/.curriculum/checkpoints/runs/<run_id>/trace.jsonl`.

Do not commit downloaded datasets, checkpoints, traces, or generated site output.

## Dataset Boundaries

Most tests mock adapters and should stay download-free. Commands that can
download data are documented in `docs/contributing/dataset-runbook.md`.

Before running dataset-backed checks, confirm the user is ready for downloads or
compute. Prefer small smoke commands, for example:

```bash
curriculumkit-sdk run vision.handwriting.mnist --epochs 1 --batch-size 32 --device cpu --no-checkpoints
```

Optional modality starters require extra dependencies:

```bash
pip install -e ".[text]"
pip install -e ".[audio]"
pip install -e ".[agent]"
```

Do not install optional dependencies or run download-heavy nodes without a clear
reason.

## Validation Ladder

Choose the lightest validation that proves the change:

```bash
.venv/bin/python -m py_compile path/to/file.py
.venv/bin/python -m pytest -q tests/test_relevant_file.py
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check adapters core curriculumkit sdk tests scripts
.venv/bin/mkdocs build --strict -f docs/mkdocs.yml
git diff --check
```

Full-repo `ruff check .` may include notebooks or local paper artifacts. Use the
project source paths above unless the task explicitly includes those artifacts.

## Common Change Patterns

Adding a node:

1. Add `nodes/<modality>/...json`.
2. Register or reuse an adapter in `adapters/registry.py`.
3. Add adapter support if the dataset constructor is new.
4. Run `curriculumkit-sdk validate <node>`.
5. Run `python scripts/generate_node_docs.py`.
6. Add focused tests.

Adding a transform:

1. Add a factory to `adapters/transforms.py`.
2. Update `docs/concepts/transforms.md`.
3. Add `tests/test_adapters.py` coverage.
4. Check shipped nodes still resolve transforms.

Adding a metric:

1. Add the implementation and registry entry in `core/evaluation.py`.
2. Update `docs/concepts/metrics.md`.
3. Add tests for metric behavior and `metric_kwargs` if relevant.

Adding SDK behavior:

1. Add the parser branch in `sdk/cli.py`.
2. Put implementation in a focused `sdk/*.py` module.
3. Test through `sdk.cli.main([...])` rather than shelling out.
4. Update `docs/contributing/sdk-cli.md`.

Adding engine behavior:

1. Keep `CurriculumEngine.run()` backward-compatible.
2. Preserve custom `trainer=` ownership: default-trainer knobs should not
   silently affect user trainers.
3. Keep failure paths resumable and traceable.
4. Add tests for success and failure semantics.
5. Update `docs/concepts/engine.md` and changelog.

## Model Training Workflows

For training or testing curricula alongside the user:

- Use `/mnt/e/datasets` through the saved config.
- Prefer `--device cpu` for tiny smoke checks unless GPU behavior is the point.
- Reduce pressure with smaller `--batch-size`, `num_workers=0`, and
  `save_checkpoints="last"` or `False`.
- For long or dataset-heavy runs, write a runbook command and let the user run
  it when compute is available.
- Use `curriculumkit-sdk list-runs` and trace JSONL files to inspect past runs
  instead of rerunning work.

## Guardrails

- Do not add AI-agent metadata directories inside this repo.
- Do not commit runtime data or downloaded datasets.
- Do not silently broaden scope from curriculum interfaces into model framework
  design.
- Do not assume optional dependencies are installed.
- Do not present a dataset-backed command as validated unless it actually ran.
- If a task asks for generated node docs, run `scripts/generate_node_docs.py`
  and include the generated files.

## Current Known Deferred Items

See `TASKS/24-requirements-gap-sweep.md` for node gaps deliberately deferred
because they are not available in the local dependency set or need heavier
adapter design.
