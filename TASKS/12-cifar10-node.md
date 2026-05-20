# Task 12 — CIFAR-10 Capability Node

**Type:** Agent task  
**Prerequisites:** Tasks 01–11 complete. `curriculumkit-sdk` is installed and working.  
**Blocks:** Task 13 (docs reference this node).

---

## Objective

Add the CIFAR-10 capability node by following the contributor workflow exactly as an external contributor would. This task simultaneously adds a valuable node and validates that the SDK and contributor path actually work end-to-end.

Do not author the node JSON by hand. Use `curriculumkit-sdk new-node` to scaffold it, then edit. If the SDK command is awkward to use at any point, fix the SDK as part of this task and note what changed.

---

## Input Schema Difference — Read This First

CIFAR-10 has a different input schema than the existing MNIST and Fashion-MNIST nodes:

| Node | Shape | Channels | Size |
|------|-------|----------|------|
| vision.handwriting.mnist | `[1, 28, 28]` | greyscale | 28×28 |
| vision.handwriting.fashion | `[1, 28, 28]` | greyscale | 28×28 |
| vision.classification.cifar10 | `[3, 32, 32]` | RGB | 32×32 |

This means **CIFAR-10 cannot be chained after MNIST/Fashion using the SimpleCNN from `examples/mnist_to_fashion.py`** — the input shapes are incompatible. The right solution (using the callback to adapt the model between stages) is a documentation topic, not a code task. This task adds CIFAR-10 as a standalone node. Chaining it with the earlier vision nodes is left for a future example.

---

## Deliverables

```
nodes/vision/
  classification.cifar10.json     # authored via SDK, then edited
examples/
  cifar10_standalone.py           # complete runnable example, CIFAR-10 only
tests/
  test_cifar10_node.py            # schema validation + adapter contract test
```

---

## Step 1 — Scaffold with the SDK

```bash
curriculumkit-sdk new-node \
  --modality vision \
  --id vision.classification.cifar10 \
  --out nodes/vision/classification.cifar10.json
```

Then edit the generated file to match the specification below. If the `new-node` command produces a file that requires significant manual correction beyond filling in values, fix the template or the command so it scaffolds closer to correct.

---

## Node Specification

```json
{
  "id": "vision.classification.cifar10",
  "version": "1.0.0",
  "modality": "vision",
  "dataset_adapter": "torchvision.cifar10",
  "transforms": ["normalize_imagenet", "resize_32x32"],
  "input_schema": {
    "shape": [3, 32, 32],
    "dtype": "float32",
    "range": [0, 1]
  },
  "target_schema": {
    "classes": 10
  },
  "task": "classification",
  "evaluation": {
    "metric": "accuracy",
    "threshold": 0.70
  },
  "prerequisites": ["vision.handwriting.fashion"],
  "difficulty": 0.55,
  "dataset_license": "MIT",
  "dataset_source": "https://www.cs.toronto.edu/~kriz/cifar.html",
  "requires_competencies": ["vision.clothing.classification"],
  "grants_competencies": ["vision.natural.classification"],
  "generator": null
}
```

**Threshold note:** 0.70 is the right target for a small CNN on CIFAR-10. A SimpleCNN-class model will typically reach 65–75% on CIFAR-10. Setting the threshold higher would require a much deeper architecture and long training times. This is documented explicitly so future contributors know it is not a mistake.

---

## Step 2 — Validate

```bash
curriculumkit-sdk validate nodes/vision/classification.cifar10.json
curriculumkit-sdk check-adapter nodes/vision/classification.cifar10.json --samples 5
```

Both must pass. Fix any SDK issues encountered.

---

## Step 3 — `examples/cifar10_standalone.py`

A complete, runnable script. Real dataset download (~170MB on first run). Must run with `python examples/cifar10_standalone.py`.

```python
# pip install -e . torch torchvision
# python examples/cifar10_standalone.py
#
# Trains a CNN on CIFAR-10 (32x32 RGB, 10 classes).
# Target accuracy: 70% — achievable in 20-30 epochs on CPU.
# Dataset downloads automatically on first run (~170MB).
#
# CIFAR-10 has a different input schema to MNIST/Fashion (3-channel RGB
# vs 1-channel greyscale). To chain CIFAR-10 after those stages in a
# single curriculum.run() call, use the callback to adapt the model
# architecture between stages. See docs/concepts/callback.md.

import torch
import torch.nn as nn
import curriculumkit as curriculum


class CIFAR10CNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def on_stage_complete(model, stage, metrics):
    print(f"\n  >> Stage '{stage}' complete")
    print(f"     accuracy : {metrics['primary_score']:.4f}")
    print(f"     threshold: {metrics['threshold']:.4f}  met={metrics['threshold_met']}")
    return model


if __name__ == "__main__":
    model = CIFAR10CNN()

    results = curriculum.run(
        ["vision.classification.cifar10"],
        model=model,
        train_ratio=0.8,
        progression_threshold=None,
        max_epochs=30,
        on_stage_complete=on_stage_complete,
    )

    print("\n--- Run complete ---")
    for r in results:
        status = "✓" if r.evaluation.threshold_met else "✗"
        print(f"  {status} {r.node_id:45s} accuracy={r.evaluation.primary_score:.4f}  epochs={r.epochs_run}")
```

Note: `CIFAR10CNN` includes BatchNorm and Dropout. Without these, a small CNN struggles to get past ~60% on CIFAR-10. This is the minimum architecture that reliably reaches the 70% threshold.

---

## Step 4 — Tests

`tests/test_cifar10_node.py` must cover:
1. `nodes/vision/classification.cifar10.json` passes schema validation
2. `input_schema.shape` is `[3, 32, 32]` (not the MNIST shape — explicit regression test)
3. Adapter returns samples with `observation.shape == (3, 32, 32)` (mock data)
4. Adapter returns samples with `observation.dtype == torch.float32`
5. `dataset_adapter` value `"torchvision.cifar10"` is registered in `adapters/registry.py`

---

## Step 5 — Update node registry docs

Run:
```bash
python scripts/generate_node_docs.py
```

Verify `docs/nodes/vision/classification.cifar10.md` was generated and contains the correct schema details.

Update `docs/mkdocs.yml` to add the new node page to the nav under Node Registry.

---

## Acceptance Criteria

- `curriculumkit-sdk validate nodes/vision/classification.cifar10.json` exits 0
- `python -m pytest tests/test_cifar10_node.py` passes (5/5)
- `python -m pytest tests/` still passes (all existing tests unaffected)
- `python examples/cifar10_standalone.py` runs to completion with visible training output
- `docs/nodes/vision/classification.cifar10.md` exists and is generated (not hand-written)

---

## Do Not

- Author the node JSON from scratch without using the SDK scaffold — the SDK validation is part of what this task proves
- Set the threshold above 0.75 — CIFAR-10 on a small CNN will not reliably exceed this
- Chain CIFAR-10 with MNIST/Fashion in the same `curriculum.run()` call — the input schema incompatibility is real and the solution (callback-driven model adaptation) belongs in the docs, not in a rushed example
- Add a `normalize_imagenet` transform if it is not already registered in `adapters/transforms.py` — check first; add it there if missing (it was specified in Task 03)
