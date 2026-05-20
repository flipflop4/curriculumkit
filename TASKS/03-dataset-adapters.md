# Task 03 — Dataset Adapters & Unified Sample API

**Type:** Agent task  
**Prerequisites:** Task 02 complete — node specs and schema exist.  
**Blocks:** Tasks 04, 05, 07.

---

## Objective

Implement dataset adapters for MNIST, Fashion-MNIST, and CIFAR-10 that expose a unified sample API. The adapter reads a capability node spec and returns data in a consistent format regardless of the underlying dataset.

---

## Context

From `PLANNING/ai-curriculum-platform.md`:

> The platform does not host datasets. It provides adapters that fetch, normalize, and expose them.

The adapter layer is the boundary between the platform's schema world and the real data world. Design constraints:

- **PyTorch/torchvision is the v1 backend.** Be explicit about this. Do not attempt to support JAX or TensorFlow in v1. Design the abstract interface so non-PyTorch backends can be added later, but ship only the torchvision implementation.
- **The unified sample format is the contract.** All adapters return the same structure. Downstream code (the engine) depends only on this format, never on adapter internals.
- **Train/val split happens at the adapter level.** The node spec has `train_ratio` (default 0.8). The adapter splits the training data into train and val. The test split (where available) is kept separate for final evaluation.
- **Transforms are resolved by name.** Node specs list transforms as strings (e.g. `"normalize_0_1"`, `"resize_28x28"`). The adapter maps these strings to actual torchvision transform objects. If a transform name is unknown, raise `ValueError` with the unknown name.
- **Tests must not download real datasets.** Use mock data or monkeypatching. Real downloads happen at runtime, not in CI.

---

## Unified Sample Format

Every adapter returns samples in this structure:

```python
{
    "observation": torch.Tensor,   # matches node's input_schema.shape and dtype
    "target": int | torch.Tensor,  # for classification: class index int
    "metadata": {
        "node_id": str,            # e.g. "vision.handwriting.mnist"
        "node_version": str,       # e.g. "1.0.0"
        "split": str,              # "train", "val", or "test"
        "index": int,              # index within the split
    }
}
```

For RL/sequential settings (not v1, but reserved):

```python
{
    "observation": torch.Tensor,
    "target": int | torch.Tensor,
    "metadata": { ... },
    "reward": float,               # 0.0 in supervised settings
    "done": bool,                  # False in supervised settings
    "next_observation": None,      # None in supervised settings
}
```

Include the `reward`, `done`, `next_observation` keys in the base sample dataclass with defaults. This reserves the interface without implementing it.

---

## Deliverables

```
adapters/
  __init__.py
  base.py              # Abstract base class + Sample dataclass
  transforms.py        # Named transform registry: string → torchvision.transforms object
  torchvision_adapter.py   # Implementation for torchvision datasets
  registry.py          # Maps adapter strings to adapter classes
tests/
  test_adapters.py
```

---

## File Specifications

### `adapters/base.py`

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
import torch

@dataclass
class Sample:
    observation: torch.Tensor
    target: int | torch.Tensor
    metadata: dict
    reward: float = 0.0
    done: bool = False
    next_observation: Optional[torch.Tensor] = None

class BaseAdapter(ABC):
    def __init__(self, node_spec: dict, data_root: str = "~/.curriculum/data"):
        self.node_spec = node_spec
        self.data_root = data_root

    @abstractmethod
    def get_dataset(self, split: str) -> torch.utils.data.Dataset:
        """Return a Dataset for the given split: 'train', 'val', or 'test'."""
        ...

    @abstractmethod
    def get_dataloader(
        self, split: str, batch_size: int = 32, shuffle: bool = True
    ) -> torch.utils.data.DataLoader:
        ...

    @abstractmethod
    def get_sample(self, split: str, index: int) -> Sample:
        ...
```

### `adapters/transforms.py`

Registry mapping transform name strings to callables:

| Name | Implementation |
|------|----------------|
| `normalize_0_1` | Divide by 255 if uint8, else identity (torchvision `ToTensor` handles this) |
| `resize_28x28` | `transforms.Resize((28, 28))` |
| `resize_32x32` | `transforms.Resize((32, 32))` |
| `normalize_imagenet` | `transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])` |

Include a `resolve_transforms(transform_names: list[str]) -> transforms.Compose` function. Raise `ValueError` on unknown names.

### `adapters/torchvision_adapter.py`

Subclass `BaseAdapter`. Supported `dataset_adapter` values:

| Node field value | torchvision class |
|-----------------|-------------------|
| `torchvision.mnist` | `torchvision.datasets.MNIST` |
| `torchvision.fashionmnist` | `torchvision.datasets.FashionMNIST` |
| `torchvision.cifar10` | `torchvision.datasets.CIFAR10` |

Train/val split: use `torch.utils.data.random_split` with a fixed seed (42) for reproducibility. The split ratio comes from the node spec's `train_ratio` field (default 0.8 if not present).

All returned samples must match the node's `input_schema` shape and dtype.

### `adapters/registry.py`

```python
ADAPTER_REGISTRY = {
    "torchvision.mnist": TorchvisionAdapter,
    "torchvision.fashionmnist": TorchvisionAdapter,
    "torchvision.cifar10": TorchvisionAdapter,
}

def get_adapter(node_spec: dict, **kwargs) -> BaseAdapter:
    key = node_spec["dataset_adapter"]
    if key not in ADAPTER_REGISTRY:
        raise ValueError(f"No adapter registered for '{key}'")
    return ADAPTER_REGISTRY[key](node_spec, **kwargs)
```

---

## Test Specification (`tests/test_adapters.py`)

All tests must use mock/synthetic data — no real dataset downloads.

Tests must cover:
1. `resolve_transforms(["normalize_0_1", "resize_28x28"])` returns a `Compose` object
2. `resolve_transforms(["unknown_transform"])` raises `ValueError`
3. Adapter returns a `Sample` with `observation.shape == (1, 28, 28)` for MNIST node spec
4. Adapter returns a `Sample` with `observation.dtype == torch.float32`
5. Sample `metadata` dict contains `node_id`, `node_version`, `split`, `index`
6. Train/val split produces non-overlapping index sets
7. `get_adapter` raises `ValueError` for an unknown `dataset_adapter` string
8. `get_dataloader` returns batches where `observation` has shape `(batch_size, 1, 28, 28)`

Use `unittest.mock.patch` to mock `torchvision.datasets.MNIST.__init__` and `__getitem__` with synthetic tensors.

---

## pyproject.toml additions

Add to the `[project]` dependencies:

```toml
dependencies = [
    "torch>=2.0",
    "torchvision>=0.15",
    "jsonschema>=4.0",
]
```

---

## Acceptance Criteria

- `python -m pytest tests/test_adapters.py` passes (8/8 tests)
- `adapters.registry.get_adapter(mnist_node_spec)` returns a `TorchvisionAdapter` instance
- All returned samples match the node's `input_schema`

---

## Do Not

- Download real datasets in any test
- Implement JAX, TensorFlow, or other backends
- Implement the training loop (that is the engine's job in Task 04)
- Add any transforms not listed above — the registry grows as nodes require new ones
