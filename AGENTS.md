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

- `core/` - engine, evaluation, checkpointing, trace logging, scheduler,
  mix, consolidation callbacks.
- `adapters/` - dataset adapters (torchvision, hf_text, torchaudio, gym,
  synthetic, multimodal_caption, av_sync, tooluse) and transform registry.
- `nodes/` - JSON capability node specs organised by modality. Eleven
  modalities are supported: `vision`, `text`, `audio`, `agent`,
  `symbolic`, `memory`, `multimodal`, `tooluse`, `meta`, `structural`,
  `social`. See `docs/concepts/nodes.md` for taxonomy.
- `sdk/` - `curriculumkit-sdk` commands.
- `docs/` - MkDocs source and generated node reference pages.
- `tests/` - mocked/local tests; these should not download datasets.
- `TASKS/` - durable planning and implementation history.

## Public Surface

Use these APIs as compatibility boundaries:

- `curriculumkit.run(stages, model, **kwargs)`
- `curriculumkit.mix(*stage_ids, weights=None, threshold="min")`
- `curriculumkit.interleave(*stages, cycles=2)`
- `curriculumkit.spiral(*stages, period=1, revisits=1)`
- `curriculumkit.list_runs(checkpoint_dir=None)`
- `curriculumkit.register_metric(name, fn)`
- `curriculumkit.consolidation.replay_memory(buffer_size=1024, p_replay=0.1)`
- `curriculumkit.consolidation.sleep_phase(epochs=1, lr_scale=0.1)`
- `curriculumkit.consolidation.freeze_module(pattern)`
- `curriculumkit.consolidation.prune_unused(amount=0.1, module_types=...)`
- `curriculumkit.consolidation.evaluate_routing_entropy()`
- `curriculumkit-sdk new-node` (now accepts `--category`, `--phase`, `--pressure`)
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
pip install -e ".[multimodal]"   # Flickr30k caption, UCF101 audio-video sync
```

Do not install optional dependencies or run download-heavy nodes without a clear
reason.

`symbolic`, `memory`, `meta`, `structural` (novelty), and `tooluse` nodes
are dependency-free (synthetic data or stdlib only) and safe to run
without network access. `multimodal.*` and `meta.fewshot.omniglot.v1`
trigger downloads — surface them in `docs/contributing/dataset-runbook.md`
and `RUNBOOK.local.md` rather than running them yourself.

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

Adding a synthetic / procedural adapter:

1. Subclass `_BaseSyntheticAdapter` in `adapters/synthetic_adapter.py`
   (or, for tooluse-style envs, subclass `BaseAdapter` directly).
2. Use `_sample_rng(seed, split, index)` for reproducible PRNG.
3. Yield `Sample(observation, target, metadata=...)`; provide a custom
   `collate_fn` if the sample carries dicts or heterogeneous metadata.
4. Register the adapter key in `adapters/registry.py`.

Adding a consolidation callback:

1. Add it to `core/consolidation.py`, returning the engine callback
   signature (`(model, stage_id, [epoch,] metrics) -> model`).
2. Operate only on what the engine exposes (model + buffer attached as
   `model._curriculum_*`). Do not reach into engine internals.
3. Raise `CallbackError` on missing prerequisites — never silently no-op.
4. Re-export from `core/__init__.py` and the `curriculumkit.consolidation`
   shim.
5. Add tests with tiny CPU models that verify the side-effect
   (parameter change, freeze, pruning ratio, etc.).

Adding a structural-stress node:

1. Use `modality: "structural"`, `category: "structural"`, a high
   `phase`, and `pressures` listing the stress types
   (`interference`, `novelty`, `compression`, `sparse_compute`).
2. For novelty nodes, declare `holdout_classes` so train hides those
   labels while val keeps them.
3. The torchvision adapter wires `holdout_classes` automatically; other
   adapters can opt in by calling `adapters.base.apply_holdout_filter`.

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

- `TASKS/24-requirements-gap-sweep.md` — torchvision gaps (notMNIST,
  imagewoof) and HF image-dataset coverage.
- Lip-reading nodes (LRW/LRS) — require academic-licensed datasets; no
  adapter today. See `docs/contributing/dataset-runbook.md` for sourcing.
- Browser-control tool-use node — would need a headless-browser harness
  (Playwright). Out of scope until a contributor needs it.
- Self-modification nodes (architecture search, expert spawning) — left
  to the model layer. `evaluate_routing_entropy()` reads MoE state but
  does not mutate it. The curriculum stays a curriculum.
