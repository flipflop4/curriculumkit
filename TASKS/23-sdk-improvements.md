# Task 23 — SDK Improvements

**Wave:** 5 (final code wave; runs after all engine waves land)

**Files you will touch:**

- `sdk/cli.py`
- New `sdk/list_nodes.py`
- New `sdk/doctor.py`
- New `sdk/run_node.py`
- `sdk/new_node.py` (add `--task` flag, optional `--param-transforms`)
- `sdk/templates/node_template.json` (small refresh)
- `tests/test_sdk.py` (extend; or new tests/test_sdk_extras.py)
- `docs/contributing/nodes.md`
- New `docs/contributing/sdk-cli.md`
- `docs/mkdocs.yml`
- `docs/changelog.md`

**Files you must NOT touch:** `core/*`, `adapters/*`, `nodes/*`.

---

## Context

The SDK ships three commands: `new-node`, `validate`, `check-adapter`.
This task rounds out the CLI so users can introspect the local
registry, sanity-check their environment, and smoke-test individual
nodes.

## What to add

### 1. `sdk list-nodes`

`curriculumkit-sdk list-nodes [--modality vision] [--task classification] [--format table|json]`

- Lists every node in `nodes/` that passes schema validation.
- Filters: modality, task.
- Table format mirrors `docs/nodes/index.md`. JSON format dumps the
  raw node specs.
- Exits 0 unconditionally unless a node fails schema validation, in
  which case it exits 1 and prints which node and why.

Implementation: walk `ROOT / "nodes"`, skip `schema.json`, validate
each, render.

### 2. `sdk doctor`

`curriculumkit-sdk doctor`

A pre-flight check. Emits a summary table of:

- Python version (warn below 3.10).
- `torch` version and CUDA availability (note device name if present).
- `torchvision` version.
- `jsonschema` importable.
- `~/.curriculum/data` exists and is writable.
- `~/.curriculum/checkpoints` exists and is writable.
- Estimated free disk space at `~/.curriculum/` mountpoint.
- Number of registered nodes / adapters.

Exits 0 if all checks pass, 1 if any error-level check fails, 0 with
warnings printed otherwise.

### 3. `sdk run`

`curriculumkit-sdk run <stage_id> [<stage_id> ...] [--epochs N] [--batch-size N] [--no-checkpoints] [--device cpu|cuda]`

- Builds a tiny default model the node's input shape can drive (a
  flatten → small MLP for now; document the limitation).
- Calls `curriculum.run` with the stages and the chosen options.
- Useful for "is this node alive in my environment" tests.
- Streams output to stdout.
- Exits non-zero on failure.

**Note:** this command actually downloads data and runs training.
Tests for this command must monkeypatch the adapter — do NOT add a
test that triggers a real download. Put a "tested manually with X
node" line in the runbook.

### 4. `sdk new-node` improvements

- `--task` flag: defaults to `classification`; sets `task` in the
  generated JSON.
- `--difficulty` flag: float in [0, 1], defaults to 0.5.
- `--param-transforms` flag: if present, generates the
  `transforms` block as a list of object-form entries instead of
  bare strings. Demonstrates the schema feature added in Task 16.
- If the output path already exists, abort with `EEXIST`-style error
  unless `--force` is given.

### 5. `sdk new-node` template refresh

Update `sdk/templates/node_template.json` to reference real
transforms after the Task 16 expansion. Add `metric_kwargs` and
`__note__`-style commentary for the new fields if Task 17 added
them.

### 6. `sdk list-runs` (optional — depends on Task 21)

If Task 21 landed `curriculumkit.list_runs`, expose it as:

`curriculumkit-sdk list-runs [--checkpoint-dir DIR]`

Tabular output with `run_id`, `started_at`, stage count, success
flag.

## Tests

Add to `tests/test_sdk.py` or new `tests/test_sdk_extras.py`:

- `list-nodes` lists at least the canonical nodes; filter flags work.
- `doctor` exits 0 on a healthy environment (skip on CI machines
  where torch may not be present? — no, torch IS a hard dependency.
  Assume it's there.).
- `new-node --task regression --difficulty 0.4` produces a node with
  those values.
- `new-node` refuses to overwrite without `--force`.
- `new-node --param-transforms` produces object-form transforms list.
- `run` with a monkeypatched adapter completes (no real download).

Run: `pytest -x -q`.

## Docs

- New `docs/contributing/sdk-cli.md` — reference page for every SDK
  command, every flag, expected output.
- Update `docs/contributing/nodes.md` to mention the new flags.
- Link from `docs/mkdocs.yml` under Contributing.
- Changelog entry.

## Commit

```
SDK CLI: list-nodes, doctor, run, list-runs; new-node gains --task,
--difficulty, --param-transforms, --force

- curriculumkit-sdk list-nodes [--modality] [--task] [--format]
- curriculumkit-sdk doctor — environment sanity check
- curriculumkit-sdk run <node> ... — smoke-run a node with a small
  default model
- list-runs surfaces trace summaries from the persistent run log
- new-node honours --task, --difficulty, --param-transforms, --force
- New docs/contributing/sdk-cli.md reference
```
