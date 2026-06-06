# Publishing A Node

Use the SDK path for new nodes. This validates the contributor workflow and
keeps node specs consistent.

## Create The Spec

```bash
curriculumkit-sdk new-node \
  --modality vision \
  --id vision.your.node \
  --out nodes/vision/your.node.json
```

The generated file is a valid starting point. Edit these fields:

Useful creation flags include `--task`, `--difficulty`, `--param-transforms`,
and `--force`. See [SDK CLI](sdk-cli.md) for the full command reference.

```json
{
  "id": "vision.your.node",
  "version": "1.0.0",
  "modality": "vision",
  "dataset_adapter": "torchvision.mnist",
  "transforms": ["normalize_0_1", "resize_28x28"],
  "input_schema": {"shape": [1, 28, 28], "dtype": "float32", "range": [0, 1]},
  "target_schema": {"classes": 10},
  "task": "classification",
  "evaluation": {"metric": "accuracy", "threshold": 0.9},
  "prerequisites": [],
  "difficulty": 0.2,
  "dataset_license": "MIT",
  "dataset_source": "https://example.com/dataset",
  "requires_competencies": [],
  "grants_competencies": ["vision.example.classification"],
  "generator": null
}
```

`dataset_adapter` must already be registered, or you must add an adapter.
`input_schema` must match the tensors returned by the adapter. `evaluation`
defines the metric and stage threshold.

For external datasets, `dataset_source` must point to the upstream dataset page
or dataset card. For procedural nodes generated inside curriculumkit, use an
internal source such as `urn:curriculumkit:synthetic:your_generator`. Do not use
the curriculumkit repository URL as a placeholder for generated data.

## Validate The Spec

```bash
curriculumkit-sdk validate nodes/vision/your.node.json
```

Validation checks the JSON schema, registered adapter, and dataset source. HTTP
sources are checked for reachability when the network is available; internal
`urn:curriculumkit:...` sources are validated as local provenance identifiers.

## Check The Adapter

```bash
curriculumkit-sdk check-adapter nodes/vision/your.node.json --samples 5
```

The adapter check loads samples and verifies shape, dtype, range, and metadata.
Run this before opening a pull request.

## Write A Test

Add a focused test under `tests/`. Use mocked or synthetic data so the test suite
does not download external datasets.

```python
def test_your_node_input_schema_is_expected():
    node = validate_node("nodes/vision/your.node.json")

    assert node["input_schema"]["shape"] == [1, 28, 28]
```

## Run The Suite

```bash
python -m pytest tests/
ruff check .
mkdocs build --strict -f docs/mkdocs.yml
```

## Open A Pull Request

Include the node spec, tests, and generated docs if the node registry changed.
Mention any new dataset license or adapter behaviour in the PR description.

## See also

- [Writing an adapter](adapters.md)
- [Capability nodes](../concepts/nodes.md)
- [Node registry](../nodes/index.md)
