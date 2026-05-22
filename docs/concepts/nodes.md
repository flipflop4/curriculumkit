# Capability Nodes

A capability node is a versioned JSON file that tells curriculumkit how to train
and evaluate one learning stage. A node names the dataset adapter, transforms,
input schema, target schema, evaluation metric, threshold, prerequisite nodes,
source URL, and dataset license.

Nodes do not contain raw data. They describe how data should be loaded and what
shape the model should expect.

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
  "dataset_license": "CC BY-SA 3.0",
  "dataset_source": "http://yann.lecun.com/exdb/mnist/",
  "requires_competencies": [],
  "grants_competencies": ["vision.digit.classification"],
  "generator": null
}
```

The `id` is the stable name used in `curriculum.run()`. The `version` makes a
node reproducible as its metadata changes. `dataset_adapter` must be registered
in the adapter registry. `input_schema` and `target_schema` define compatibility
with models and mix stages. `evaluation.threshold` controls when the engine can
advance.

When a stage declares `prerequisites`, the engine checks whether those node IDs
appear earlier in the requested run. Missing prerequisites emit a warning by
default. Pass `strict_prerequisites=True` to make that warning a
`CurriculumConfigError`.

Two nodes can be mixed only when their input and target schemas are compatible.
MNIST and Fashion-MNIST both use `[1, 28, 28]` inputs and 10 classes. CIFAR-10
uses `[3, 32, 32]`, so it is a separate stage that needs a model adapted for RGB
input.

## Parameterised transforms

The `transforms` array accepts either bare strings or objects with a `name`
key. Object entries forward their remaining keys to the transform factory:

```json
"transforms": [
  "random_horizontal_flip",
  "random_crop_padded_4",
  {"name": "normalize_mean_std", "mean": [0.5, 0.5, 0.5], "std": [0.2, 0.2, 0.2]}
]
```

See [Transforms reference](transforms.md) for the registered keys and their
parameters.

## See also

- [Curriculum engine](engine.md)
- [Versioning](versioning.md)
- [Publishing a node](../contributing/nodes.md)
