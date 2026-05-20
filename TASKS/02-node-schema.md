# Task 02 — Node Schema & Canonical Node Specs

**Type:** Agent task  
**Prerequisites:** Task 01 complete — folder structure exists.  
**Blocks:** Tasks 03, 04, 08, 09.

---

## Objective

Define the JSON Schema for capability nodes, write the two canonical node specs (MNIST and Fashion-MNIST), and implement a validation utility. No Python training logic — this task is purely the declarative data layer.

---

## Context

From `PLANNING/ai-curriculum-platform.md`: The Capability Node is the core abstraction. It is declarative JSON — it references datasets and adapters, it does not contain them. Key design constraints:

- **Nodes are versioned from day one.** The schema must include `version` (semver string).
- **The schema must be conservative and stable.** Breaking changes to the schema break every node in the ecosystem. Add fields liberally in v1; remove or rename nothing without a major version bump.
- **Competency fields are free-text in v1.** `requires_competencies` and `grants_competencies` are arrays of strings. Machine-readable semantics are post-MVP.
- **Multidimensional competency is reserved.** The `evaluation` object uses `metric` + `threshold` in v1, but must support a future `competencies` dict. Reserve the field (allow it in the schema as an optional object) even if no v1 node uses it.
- **Dataset license and source are required fields** (from `PLANNING/ai-curriculum-hosting-licensing.md`). Every node must declare what it's referencing and under what terms.
- **`generator` is an optional reserved field** for synthetic data nodes. Set it to `null` in v1 canonical nodes. Do not implement the generator protocol — just reserve the field in the schema.
- **`difficulty`** is a float in [0, 1]. It is a rough editorial signal, not a computed metric.

---

## Deliverables

```
nodes/
  schema.json                          # JSON Schema (draft-07) for all capability nodes
  vision/
    handwriting.mnist.json             # Canonical MNIST node spec
    handwriting.fashion.json           # Canonical Fashion-MNIST node spec
sdk/
  validate_node.py                     # CLI utility: python -m sdk.validate_node <path>
tests/
  test_node_schema.py                  # pytest tests for schema validation
```

---

## Node Schema Specification

The schema must validate all of the following fields:

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| `id` | string | yes | Dot-separated namespace: `<modality>.<domain>.<task>`. Pattern: `^[a-z][a-z0-9]*(\.[a-z][a-z0-9]*)+$` |
| `version` | string | yes | Semver: `^[0-9]+\.[0-9]+\.[0-9]+$` |
| `modality` | string | yes | Enum: `vision`, `text`, `audio`, `agent` |
| `dataset_adapter` | string | yes | Dotted adapter reference: `torchvision.mnist`, `huggingface.squad`, etc. |
| `transforms` | array of strings | yes | Can be empty array. Named transform identifiers. |
| `input_schema` | object | yes | Must contain `shape` (array of ints), `dtype` (string), `range` (array of two numbers) |
| `target_schema` | object | yes | Minimum: `task`-appropriate fields. For classification: `classes` (int). |
| `task` | string | yes | Enum: `classification`, `segmentation`, `detection`, `generation`, `regression`, `rl`, `imitation` |
| `evaluation` | object | yes | Must contain `metric` (string) and `threshold` (number in [0,1]). Optional: `competencies` (object, reserved) |
| `prerequisites` | array of strings | yes | Array of node IDs. Can be empty. |
| `difficulty` | number | yes | Float in [0, 1] |
| `dataset_license` | string | yes | SPDX identifier or free-text. E.g. `CC-BY-SA-3.0` |
| `dataset_source` | string (uri) | yes | Canonical URL for the dataset |
| `requires_competencies` | array of strings | no | Free-text competency identifiers |
| `grants_competencies` | array of strings | no | Free-text competency identifiers |
| `generator` | null or object | no | Reserved for synthetic generators. Must be `null` in v1 canonical nodes. |

### Canonical Node Specs

**`nodes/vision/handwriting.mnist.json`:**

```json
{
  "id": "vision.handwriting.mnist",
  "version": "1.0.0",
  "modality": "vision",
  "dataset_adapter": "torchvision.mnist",
  "transforms": ["normalize_0_1", "resize_28x28"],
  "input_schema": {
    "shape": [1, 28, 28],
    "dtype": "float32",
    "range": [0, 1]
  },
  "target_schema": {
    "classes": 10
  },
  "task": "classification",
  "evaluation": {
    "metric": "accuracy",
    "threshold": 0.92
  },
  "prerequisites": [],
  "difficulty": 0.15,
  "dataset_license": "CC-BY-SA-3.0",
  "dataset_source": "http://yann.lecun.com/exdb/mnist/",
  "requires_competencies": [],
  "grants_competencies": ["vision.handwriting.recognition"],
  "generator": null
}
```

**`nodes/vision/handwriting.fashion.json`:**

```json
{
  "id": "vision.handwriting.fashion",
  "version": "1.0.0",
  "modality": "vision",
  "dataset_adapter": "torchvision.fashionmnist",
  "transforms": ["normalize_0_1", "resize_28x28"],
  "input_schema": {
    "shape": [1, 28, 28],
    "dtype": "float32",
    "range": [0, 1]
  },
  "target_schema": {
    "classes": 10
  },
  "task": "classification",
  "evaluation": {
    "metric": "accuracy",
    "threshold": 0.88
  },
  "prerequisites": ["vision.handwriting.mnist"],
  "difficulty": 0.35,
  "dataset_license": "MIT",
  "dataset_source": "https://github.com/zalandoresearch/fashion-mnist",
  "requires_competencies": ["vision.handwriting.recognition"],
  "grants_competencies": ["vision.clothing.classification"],
  "generator": null
}
```

---

## `sdk/validate_node.py`

CLI entry point:

```bash
python -m sdk.validate_node nodes/vision/handwriting.mnist.json
```

Output:
- On success: `✓ vision.handwriting.mnist@1.0.0 is valid`
- On failure: schema validation error with the failing field path and reason

Use `jsonschema` library. Load `nodes/schema.json` as the schema. Validate the provided file.

---

## Test Specification (`tests/test_node_schema.py`)

Tests must cover:
1. Both canonical node files pass schema validation
2. A node missing a required field fails validation with a descriptive error
3. A node with an invalid `id` pattern fails (e.g. `"vision"` — single segment)
4. A node with `version` not in semver format fails
5. A node with `difficulty` outside [0, 1] fails
6. A node with an unknown `modality` value fails
7. A node with `generator: null` passes (reserved but valid)
8. A node with `evaluation.competencies` as an object passes (reserved field accepted)

---

## Acceptance Criteria

- `python -m pytest tests/test_node_schema.py` passes (8/8 tests)
- `python -m sdk.validate_node nodes/vision/handwriting.mnist.json` prints success
- `python -m sdk.validate_node nodes/vision/handwriting.fashion.json` prints success
- `nodes/schema.json` is valid JSON Schema (draft-07)

---

## Do Not

- Write Python classes representing nodes (the schema is declarative JSON)
- Implement the generator protocol
- Define Python transform implementations (`normalize_0_1` etc. are identifiers only at this stage — matched to implementations in Task 03)
- Add CIFAR-10 node spec — that comes after the MVP two-stage demo is working
