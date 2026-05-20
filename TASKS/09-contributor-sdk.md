# Task 09 — Contributor SDK

**Type:** Agent task  
**Prerequisites:** Task 08 complete — full MVP working.  
**Blocks:** Task 10 (docs).

---

## Objective

Build the contributor toolkit: the minimum tooling needed for someone to author, validate, and publish a new capability node. The SDK is the platform's growth mechanism — if contributing is hard, the ecosystem doesn't grow.

From `PLANNING/ai-curriculum-platform.md`:

> The platform succeeds if contributors can publish a module in under an hour.

---

## Context

The SDK lives in `/sdk/`. It is licensed under Apache 2.0 (permissive — see `LICENSE-SDK`). It wraps the node schema validation from Task 02 and adds:

1. A `new-node` scaffold command to bootstrap a new node spec
2. A `validate` command to check a node spec against the schema
3. A `check-adapter` command to verify an adapter returns correct sample shapes

The SDK does not handle publishing to a remote registry (that's post-MVP). In v1, "publishing" means: the node JSON and adapter code are submitted via pull request to the main repository. The SDK just makes authoring and validating locally straightforward.

The CLI entry point is `curriculum-sdk` (or `curriculumkit-sdk` — match the package name from Task 00).

---

## Deliverables

```
sdk/
  __init__.py
  cli.py               # CLI entry point: curriculum-sdk <command>
  new_node.py          # Scaffold a new node JSON from template
  validate_node.py     # Validate node JSON against schema (moved/refactored from Task 02)
  check_adapter.py     # Verify adapter produces correct sample format
  templates/
    node_template.json # Template with all required fields and inline comments
tests/
  test_sdk.py
```

---

## File Specifications

### `sdk/cli.py`

Use `argparse` (not Click — no extra dependency). Subcommands:

```
curriculum-sdk new-node --modality vision --id vision.foo.bar --out nodes/vision/foo.bar.json
curriculum-sdk validate nodes/vision/foo.bar.json
curriculum-sdk check-adapter nodes/vision/foo.bar.json --samples 10
```

### `sdk/new_node.py`

Generates a new node JSON file from `sdk/templates/node_template.json`. Substitutes values provided via CLI args (`--modality`, `--id`). Writes to `--out` path.

The template must include inline JSON comments (use `//` convention or a `_comments` key — JSON doesn't support comments natively, so use a `"__note"` key for each field that explains what it does). Strip `__note` keys from the output file.

Template should be a valid node spec with sensible defaults:
- `version: "1.0.0"`
- `difficulty: 0.5` (placeholder)
- `prerequisites: []`
- `generator: null`
- `requires_competencies: []`
- `grants_competencies: []`

The generated file should pass schema validation immediately (as a valid placeholder).

### `sdk/validate_node.py`

Refactored from Task 02. Now also:
- Checks that the `dataset_source` URL is reachable (HEAD request, warn but don't fail if unreachable)
- Checks that `dataset_adapter` string has a registered adapter in `adapters/registry.py`
- Reports all errors at once (not just the first one)

Output format:
```
Validating nodes/vision/foo.bar.json...
  ✓ Schema valid
  ✓ Adapter 'torchvision.mnist' is registered
  ⚠ dataset_source URL returned 404 — check the URL
  2 checks passed, 1 warning
```

### `sdk/check_adapter.py`

Given a node JSON path, instantiates the adapter (with synthetic/mock data if possible, or the real dataset if present) and checks:
1. `get_sample("train", 0)` returns a `Sample` with correct `observation.shape`
2. `observation.dtype == float32`
3. `observation` values in the range declared in `input_schema.range`
4. `metadata.node_id` matches the node's `id` field

```
curriculum-sdk check-adapter nodes/vision/handwriting.mnist.json --samples 5
Checking adapter for vision.handwriting.mnist...
  ✓ Sample shape matches input_schema: (1, 28, 28)
  ✓ dtype: float32
  ✓ value range: [0.0, 1.0]
  ✓ metadata.node_id: vision.handwriting.mnist
  5/5 samples valid
```

---

## `pyproject.toml` additions

```toml
[project.scripts]
curriculum-sdk = "sdk.cli:main"
```

(Or `curriculumkit-sdk` — match the package name from Task 00.)

---

## `CONTRIBUTING.md` additions

Add a "Publishing a Node" section that walks through:
1. `curriculum-sdk new-node --modality vision --id vision.your.node --out nodes/vision/your.node.json`
2. Edit the generated file
3. `curriculum-sdk validate nodes/vision/your.node.json`
4. Write an adapter in `adapters/` (point to adapter writing guide)
5. `curriculum-sdk check-adapter nodes/vision/your.node.json`
6. `python -m pytest tests/` to confirm nothing is broken
7. Open a PR

---

## Test Specification (`tests/test_sdk.py`)

Tests must cover:
1. `curriculum-sdk new-node --modality vision --id vision.test.node --out /tmp/test_node.json` creates a valid file
2. The generated file passes schema validation immediately
3. The generated file contains no `__note` keys
4. `curriculum-sdk validate nodes/vision/handwriting.mnist.json` exits with code 0
5. `curriculum-sdk validate` on a malformed JSON file exits with code 1 and prints the failing field
6. `validate_node` with an unregistered adapter string prints a warning (not a failure)
7. `check_adapter` with a mock adapter returns correct output
8. `check_adapter` with wrong shape raises and prints a clear error message

---

## Acceptance Criteria

- `python -m pytest tests/test_sdk.py` passes (8/8 tests)
- `curriculum-sdk new-node --modality vision --id vision.test.node --out /tmp/test.json` works after `pip install -e .`
- `curriculum-sdk validate nodes/vision/handwriting.mnist.json` exits 0
- `curriculum-sdk validate nodes/vision/handwriting.fashion.json` exits 0

---

## Do Not

- Implement remote publishing (uploading to a registry server)
- Use Click or other CLI frameworks — `argparse` only
- Implement `check-adapter` with real dataset downloads in tests — mock the adapter
- Add commands beyond the three listed above
