# Task 18 — Node Expansion Wave 1

**Wave:** 2 (parallel-safe with Tasks 16 and 17)

**Depends on:** Task 15 (CIFAR-10 transforms fix)

**Files you will touch:**

- New `nodes/vision/*.json` files (about ten of them)
- `adapters/torchvision_adapter.py` (`DATASET_REGISTRY`)
- `adapters/registry.py` (`ADAPTER_REGISTRY`)
- `adapters/transforms.py` only if you need transforms Task 16 hasn't
  added yet — coordinate; prefer transforms that already exist in
  Task 16's deliverable
- `tests/test_node_schema.py` — extends existing schema-coverage tests
- `tests/test_cifar10_node.py` style: add a new minimal "node loads
  and adapter is registered" smoke test per node (NO data download)
- `docs/nodes/vision/*.md` — regenerated via `scripts/generate_node_docs.py`
- `docs/nodes/index.md` — same regeneration step
- `docs/changelog.md`

**Files you must NOT touch:** `core/*`, `core/evaluation.py`,
`nodes/schema.json` (Tasks 16 and 17 own schema changes — your nodes
must conform to the current shipped schema).

---

## Context

Curriculumkit ships three nodes (MNIST, Fashion-MNIST, CIFAR-10). The
platform needs a richer registry so users can build real curricula and
evaluate transfer across non-trivial gaps.

This task adds ten torchvision-backed image classification nodes,
calibrated for ramping difficulty. Each is JSON + a one-line registry
entry; no new adapter classes are needed.

## Required new nodes

All under `modality: "vision"`, `task: "classification"`. Each is a
real torchvision dataset.

| Node ID | torchvision class | Shape | Classes | Suggested threshold | Difficulty |
|---|---|---|---|---|---|
| `vision.handwriting.kmnist` | `KMNIST` | `[1,28,28]` | 10 | 0.92 | 0.18 |
| `vision.handwriting.qmnist` | `QMNIST` | `[1,28,28]` | 10 | 0.92 | 0.17 |
| `vision.handwriting.usps` | `USPS` | `[1,16,16]` → resize to 28×28 | 10 | 0.90 | 0.20 |
| `vision.handwriting.emnist_letters` | `EMNIST` (split="letters") | `[1,28,28]` | 26 | 0.85 | 0.30 |
| `vision.handwriting.semeion` | `SEMEION` | `[1,16,16]` → 28×28 | 10 | 0.85 | 0.22 |
| `vision.classification.svhn` | `SVHN` | `[3,32,32]` | 10 | 0.85 | 0.45 |
| `vision.classification.cifar100` | `CIFAR100` | `[3,32,32]` | 100 | 0.55 | 0.65 |
| `vision.classification.stl10` | `STL10` | `[3,96,96]` | 10 | 0.70 | 0.50 |
| `vision.recognition.omniglot` | `Omniglot` (background=True) | `[1,105,105]` → resize to 64×64 | 964 | 0.40 | 0.55 |
| `vision.classification.gtsrb` | `GTSRB` | `[3,32,32]` | 43 | 0.85 | 0.50 |

### Prerequisites and competencies

Wire `prerequisites`/`requires_competencies`/`grants_competencies`
sensibly. Examples:

- KMNIST / QMNIST / USPS / SEMEION: prereq `vision.handwriting.mnist`,
  grants `vision.handwriting.recognition` family.
- EMNIST_letters: prereq `vision.handwriting.mnist`, grants
  `vision.character.recognition`.
- SVHN: prereq `vision.handwriting.mnist`, grants
  `vision.natural.digit.recognition`.
- CIFAR-100: prereq `vision.classification.cifar10`, grants
  `vision.natural.finegrained.classification`.
- STL10: prereq `vision.classification.cifar10`, grants
  `vision.natural.classification.96px`.
- Omniglot: standalone (no prereq), grants `vision.character.fewshot`.
- GTSRB: prereq `vision.classification.cifar10`, grants
  `vision.signage.classification`.

These are illustrative, not load-bearing — Task 22 will add prereq
enforcement and may suggest edits.

### Transforms

Use only transforms guaranteed to exist after Tasks 15 and 16:

- `normalize_0_1` everywhere (safe starting point)
- `resize_28x28`, `resize_32x32`, `resize_64x64`, `resize_96x96`
- Optionally `random_horizontal_flip` and `random_crop_padded_4` for
  CIFAR-100 and STL10 — only if Task 16 has already merged.

If your branch races Task 16, **default to no augmentation** and add a
TODO comment in the node JSON `__note__` field if your schema permits;
the SDK strips `__note__` keys.

### Licensing

Fill `dataset_license` and `dataset_source` accurately. Use the
canonical project URL.

- KMNIST: CC-BY-SA-4.0, https://github.com/rois-codh/kmnist
- QMNIST: CC-BY-SA-3.0, https://github.com/facebookresearch/qmnist
- USPS: free for research, https://www.kaggle.com/datasets/bistaumanga/usps-dataset
- EMNIST: free for research, https://www.nist.gov/itl/products-and-services/emnist-dataset
- SEMEION: UCI ML, https://archive.ics.uci.edu/ml/datasets/Semeion+Handwritten+Digit
- SVHN: free for non-commercial research, http://ufldl.stanford.edu/housenumbers/
- CIFAR-100: MIT, https://www.cs.toronto.edu/~kriz/cifar.html
- STL10: free for non-commercial research, https://cs.stanford.edu/~acoates/stl10/
- Omniglot: MIT, https://github.com/brendenlake/omniglot
- GTSRB: CC-BY-4.0, https://benchmark.ini.rub.de/gtsrb_news.html

If any URL doesn't resolve, pick the most canonical permanent URL you
can find. The SDK validator hits these URLs.

## Adapter registry wiring

In `adapters/torchvision_adapter.py:DATASET_REGISTRY`, add the
mapping `"torchvision.<key>"` → `torchvision.datasets.<Class>` for
each new node.

In `adapters/registry.py:ADAPTER_REGISTRY`, add `"torchvision.<key>":
TorchvisionAdapter` for each.

For datasets where torchvision's API differs from MNIST-style
(`train=True/False`), inspect the torchvision source:

- `SVHN(split="train"|"test"|"extra")` — needs a small shim in
  `_build_source_dataset` for the `dataset_adapter` prefix `torchvision.svhn`.
- `EMNIST(split=...)` — passes the EMNIST split as a kwarg.
- `STL10(split="train"|"test"|"unlabeled"|"train+unlabeled")`.
- `Omniglot(background=True|False)` — background=train, evaluation=test.
- `GTSRB(split="train"|"test")`.
- `SEMEION`, `USPS` — single-arg datasets (USPS has `train`).

Pattern: in `_build_source_dataset`, branch on
`self.node_spec["dataset_adapter"]` and call the right constructor.
Keep the existing MNIST path unchanged. Document the branching at the
top of the function.

## Tests

For each new node, add a smoke test (NO download):

```python
def test_<node_short>_node_passes_schema_validation():
    node = validate_node(path)
    assert node["id"] == "<full id>"

def test_<node_short>_adapter_is_registered():
    assert node["dataset_adapter"] in ADAPTER_REGISTRY
```

Mirror the structure of `tests/test_cifar10_node.py`. Put all of these
in a single new file `tests/test_node_expansion.py` to avoid file
sprawl.

**Do not write tests that download data.** Tests that need real
samples go in the runbook (`RUNBOOK.local.md` — you may append to it,
or coordinate by leaving a `RUNBOOK.notes` file the orchestrator will
fold in).

Run: `pytest -x -q tests/test_node_expansion.py tests/test_node_schema.py`.

## Docs

Run `python scripts/generate_node_docs.py` after the JSONs are in
place. It will:

- Generate one `docs/nodes/vision/<node>.md` per node.
- Regenerate `docs/nodes/index.md`.

Commit the generated docs too. Add an entry to `docs/changelog.md`.

If `generate_node_docs.py` fails on a node whose first ID component
isn't `vision`, fix the script — it currently hard-codes `vision/` in
the doc path. Look at lines 38 and 21 of the script.

## Commit

```
Add 10 torchvision-backed nodes covering MNIST siblings and harder vision

- KMNIST, QMNIST, USPS, EMNIST_letters, SEMEION (MNIST-shape siblings)
- SVHN (natural digits, RGB)
- CIFAR-100, STL10, GTSRB (harder natural image classification)
- Omniglot (one-shot recognition canon)
- Adapter dispatch in _build_source_dataset for non-MNIST APIs
- Regenerated docs/nodes/ pages
- Smoke tests in tests/test_node_expansion.py (no data download)

Tests that exercise real data downloads are in RUNBOOK.local.md.
```
