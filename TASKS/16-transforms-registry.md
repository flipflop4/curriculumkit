# Task 16 — Transforms Registry Expansion

**Wave:** 2 (parallel-safe with Tasks 17 and 18)

**Depends on:** Task 15 (the normalize_imagenet fix lands in 15; this
task assumes it's already in)

**Files you will touch:**

- `adapters/transforms.py`
- `nodes/schema.json` (additive change — see below)
- `core/node_loader.py` (parse object-form transforms)
- `adapters/torchvision_adapter.py` (only if the param-aware transform
  resolution path goes through it — it currently does)
- `tests/test_adapters.py`
- `docs/contributing/adapters.md`, `docs/concepts/nodes.md`

**Files you must NOT touch:** `core/engine.py`, `core/evaluation.py`,
`core/mix.py`, anything under `nodes/vision/*.json` except to verify
they still validate. The node-expansion task (18) owns new node JSONs;
the metrics task (17) owns evaluation.py.

---

## Context

`adapters/transforms.py` ships four transforms:

- `normalize_0_1`
- `resize_28x28`
- `resize_32x32`
- `normalize_imagenet` (fixed in Task 15)

This is too narrow. CIFAR-10 cannot hit its 70% threshold without
augmentation; new nodes will need parameterised transforms.

## Goals

1. Add common augmentation and normalization transforms.
2. Support **parameterised transforms** in the node JSON without
   breaking the existing string-list form.

## Required new transforms

Add factory entries for at least:

- `random_horizontal_flip` (p=0.5 default)
- `random_crop_padded_4` (32×32 crop with 4-pixel reflection padding —
  the canonical CIFAR recipe)
- `random_rotation_15` (±15°)
- `color_jitter_mild` (brightness=0.2, contrast=0.2, saturation=0.2)
- `to_grayscale_1ch`
- `to_grayscale_3ch`
- `center_crop_28x28`
- `center_crop_32x32`
- `resize_64x64`
- `resize_96x96`
- `resize_224x224`
- `normalize_cifar10` (mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])
- `normalize_cifar100` (mean=[0.5071, 0.4865, 0.4409], std=[0.2673, 0.2564, 0.2762])

Plus a generic parameterised form: `normalize_mean_std` that takes
`mean: list[float]`, `std: list[float]`.

## Parameterised transform support

Today every entry in `transforms` is a bare string. Make
`transforms` accept either:

```json
"transforms": ["normalize_0_1", "resize_28x28"]
```

…or…

```json
"transforms": [
  "random_horizontal_flip",
  {"name": "normalize_mean_std", "mean": [0.5], "std": [0.5]}
]
```

Both must validate. Implementation sketch:

1. Update `nodes/schema.json` to allow `transforms[]` items to be either
   `string` or an `object` with `name` (string, required) and any other
   keys. JSON Schema: `"items": {"oneOf": [{"type": "string"}, {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}}]}`.
2. Update `adapters/transforms.py:resolve_transforms` to handle both
   forms. Refactor `TRANSFORM_REGISTRY` so each entry is a factory that
   may accept kwargs. String form calls the factory with no args; dict
   form passes the remaining keys as kwargs.
3. Unknown kwargs raise `ValueError` with a clear message.

## Tests

Add to `tests/test_adapters.py`:

- `resolve_transforms` accepts mixed string + dict items.
- `resolve_transforms([{"name": "normalize_mean_std", "mean": [0.5, 0.5, 0.5], "std": [0.2, 0.2, 0.2]}])` returns a working Compose.
- `resolve_transforms([{"name": "normalize_mean_std"}])` raises (missing required kwargs).
- `resolve_transforms([{"name": "unknown"}])` raises.
- Each new transform key resolves without error.

Add to `tests/test_node_schema.py`:

- A node spec with object-form transforms validates against the schema.
- A node spec with a transforms object missing `name` fails validation.

Run: `pytest -x -q tests/test_adapters.py tests/test_node_schema.py`.

## Docs

- Update `docs/contributing/adapters.md` with a section "Adding a
  transform" — list the registry, show how to add a new entry, show
  both string and object forms.
- Update `docs/concepts/nodes.md` to show the object-form transforms
  example.
- Add a transforms reference page at `docs/concepts/transforms.md`
  (NEW file). List every transform key, what it does, and what
  parameters (if any) it accepts. Link it from `docs/mkdocs.yml` under
  Core Concepts.
- Add an entry to `docs/changelog.md`.

## Backward compatibility

Existing nodes (string-list transforms) must continue to validate and
resolve identically. Add a regression test that loads each of the
shipped node JSONs and confirms `resolve_transforms` returns a
non-empty `Compose`.

## Commit

```
Expand transforms registry with augmentations and parameterised form

- Add random_horizontal_flip, random_crop_padded_4, random_rotation_15,
  color_jitter_mild, to_grayscale_*, center_crop_*, resize_64x64/96x96/
  224x224, normalize_cifar10, normalize_cifar100, normalize_mean_std
- Schema accepts transforms as string or {"name": ..., ...args}
- Add docs/concepts/transforms.md reference page
```
