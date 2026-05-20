# Capability Nodes

A capability node is a versioned JSON spec that describes a learning unit. It names the dataset adapter, transforms, input schema, target schema, evaluation contract, prerequisites, dataset source, and dataset license.

Nodes do not contain raw data. They describe how curriculumkit should acquire and expose data through an adapter.

```json
{
  "id": "vision.handwriting.mnist",
  "version": "1.0.0",
  "dataset_adapter": "torchvision.mnist",
  "input_schema": {"shape": [1, 28, 28], "dtype": "float32", "range": [0, 1]},
  "evaluation": {"metric": "accuracy", "threshold": 0.92}
}
```
