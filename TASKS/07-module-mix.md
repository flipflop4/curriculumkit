# Task 07 — module.mix Primitive

**Type:** Agent task  
**Prerequisites:** Tasks 03 and 04 complete — adapters and engine core exist.  
**Blocks:** Task 08 (integration).

---

## Objective

Implement `curriculum.mix()` — the first-class primitive for interleaved multi-node training. A mix creates a synthetic stage that samples from multiple nodes simultaneously. Interleaved practice improves retention and generalization; this is a legitimate curriculum technique, not a workaround.

---

## Context

From `PLANNING/ai-curriculum-platform.md`:

> `curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion")`  
> This creates a synthetic node that samples from multiple sources simultaneously.

Design constraints:

- **A mix is a first-class stage**, not a special case. It appears in the `stages` list alongside regular node IDs and is processed by the engine the same way.
- **The mix must have a stable, deterministic ID** so it can be version-pinned in `curriculum.lock.yaml` later.
- **The sampling strategy is uniform random in v1.** Each `__getitem__` call picks a source dataset with equal probability. Weighted sampling is post-MVP.
- **All source nodes must have compatible `input_schema`.** The mix validates this on construction. Incompatible shapes (e.g. mixing a 28x28 node with a 32x32 node) must raise a clear error.
- **The target schema must be handled carefully.** Mixed nodes from datasets with different class counts are allowed (the model must handle this), but the mix spec must document the union clearly. In v1, restrict mixes to nodes with identical `target_schema`.

---

## Deliverables

```
core/
  mix.py             # MixNode dataclass + MixDataset + curriculum.mix() function
tests/
  test_mix.py
```

---

## File Specifications

### `core/mix.py`

```python
@dataclass
class MixNode:
    """A synthetic curriculum node created by mixing two or more source nodes."""
    source_ids: list[str]           # e.g. ["vision.handwriting.mnist", "vision.handwriting.fashion"]
    source_specs: list[dict]        # loaded node specs
    mix_id: str                     # deterministic: "mix.<sorted_sources_hash>"
    input_schema: dict              # copied from source (validated equal)
    target_schema: dict             # copied from source (validated equal)
    sampling_weights: list[float]   # uniform in v1: [0.5, 0.5]
```

### Mix ID generation

```python
import hashlib
import json

def _make_mix_id(source_ids: list[str]) -> str:
    sorted_ids = sorted(source_ids)
    digest = hashlib.sha256(json.dumps(sorted_ids).encode()).hexdigest()[:8]
    return f"mix.{digest}"
```

The ID is deterministic from the sorted source list. Two `curriculum.mix("A", "B")` calls with the same arguments always produce the same `mix_id`.

### `MixDataset` (torch.utils.data.Dataset subclass)

```python
class MixDataset(torch.utils.data.Dataset):
    def __init__(self, datasets: list, weights: list[float] | None = None):
        ...

    def __len__(self) -> int:
        """Return the total number of samples across all source datasets."""
        ...

    def __getitem__(self, index: int) -> dict:
        """
        Map global index to (source_dataset_index, local_index).
        Return a sample dict with observation, target, and metadata that
        includes the source node_id.
        """
        ...
```

The `__getitem__` implementation should use a deterministic mapping: divide the index space proportionally across sources based on weights. This is preferable to random sampling per call because it makes the dataset reproducible when a fixed DataLoader seed is used.

Example: for two equal-weight sources of size 60000 each, indices 0–59999 map to source A, indices 60000–119999 map to source B.

### `curriculum.mix()` function

```python
def mix(*stage_ids: str) -> MixNode:
    """
    Create a mix stage from two or more capability node IDs.

    Usage:
        curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion")

    Raises:
        CurriculumConfigError: if fewer than 2 stages provided, if node specs
        cannot be loaded, or if input_schema / target_schema are incompatible.
    """
    ...
```

### Schema compatibility check

```python
def _validate_compatible(specs: list[dict]) -> None:
    """Raise CurriculumConfigError if input_schema or target_schema differ across specs."""
    ...
```

Check: `input_schema.shape`, `input_schema.dtype`, `input_schema.range`, `target_schema.classes` must be identical across all source specs.

### Engine integration

The engine's `StageScheduler` already accepts a list of stage IDs. Update it to also accept `MixNode` objects in the list. When a `MixNode` is encountered, the engine constructs a `MixDataset` instead of a single-node dataset.

In `core/scheduler.py`:

```python
def _resolve_stage(stage: str | MixNode) -> str | MixNode:
    if isinstance(stage, MixNode):
        return stage
    return stage  # regular node ID string
```

The engine checks the type when building the dataloader.

### `curriculum.mix()` exposure

In the top-level `__init__.py`:

```python
from core.mix import mix
```

So users can write `curriculum.mix(...)`.

---

## Test Specification (`tests/test_mix.py`)

All tests use synthetic data — no real dataset downloads.

Tests must cover:
1. `curriculum.mix("A", "B")` returns a `MixNode` with `mix_id` starting with `"mix."`
2. `curriculum.mix("A", "B")` and `curriculum.mix("B", "A")` produce the same `mix_id` (order-independent)
3. `curriculum.mix("A")` raises `CurriculumConfigError` (minimum 2 sources)
4. `MixDataset.__len__()` equals the sum of source dataset lengths
5. `MixDataset.__getitem__(i)` returns a valid `Sample` dict
6. Index 0 maps to source A; index `len(source_A)` maps to source B
7. Mixing two specs with different `input_schema.shape` raises `CurriculumConfigError`
8. Mixing two specs with different `target_schema.classes` raises `CurriculumConfigError`
9. Sample metadata includes the source `node_id`
10. A `MixNode` in the stages list is handled correctly by the engine (mock engine run)

---

## Acceptance Criteria

- `python -m pytest tests/test_mix.py` passes (10/10 tests)
- `curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion")` constructs correctly
- The mix stage is processed by the engine without special-casing in the main run loop

---

## Do Not

- Implement weighted sampling (uniform only in v1)
- Implement `curriculum.mix` with more than 2 sources in tests (the code should support N, but only test with 2)
- Mix nodes from different modalities (vision + text mix is post-MVP)
- Implement a MixNode as a JSON spec written to disk — it is a runtime object only in v1
