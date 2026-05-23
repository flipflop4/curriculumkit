# Execution Types

`node_execution_type` tells the engine how a node should be executed. Existing
nodes do not need to set it; missing values are treated as `dataset`.

| Type | Current behaviour |
|------|-------------------|
| `dataset` | Uses the existing registered adapter to build train and validation dataloaders. |
| `generator` | Uses the existing registered adapter path, with procedural parameters read from `generator`. |
| `environment` | Reserved for interactive reset/step/close environments. Wave 0 raises `NodeExecutionTypeNotImplementedError` unless a concrete adapter replaces the stub. |
| `cohort` | Reserved for multi-agent cohorts. Wave 0 requires `requires_model_factory: true` and a callable model factory, then raises `NodeExecutionTypeNotImplementedError` until a concrete adapter exists. |

## Dispatch Order

For each stage, the engine loads the node, applies prerequisite checks, and then
checks `node_execution_type` before model instantiation and before dataloaders
are built.

`dataset` and `generator` continue through the current adapter path. This keeps
all shipped nodes compatible with earlier releases.

`environment` and `cohort` are intentionally stopped at the dispatch gate when
their adapter is one of the sentinel stubs:

```json
{
  "dataset_adapter": "_stub.environment",
  "node_execution_type": "environment"
}
```

```json
{
  "dataset_adapter": "_stub.cohort",
  "node_execution_type": "cohort",
  "requires_model_factory": true
}
```

The stubs are registered so experimental nodes fail with a roadmap-oriented
error instead of a generic missing-adapter error.

## Cohort Model Factories

Cohort nodes must declare `requires_model_factory: true`. They also require the
`model` argument passed to `curriculumkit.run()` to be callable, because future
cohort execution will need to create multiple independent model instances from
the same supplier.

Passing a model instance to a cohort node is rejected before any adapter or
training work begins.

## Wiring A Real Environment

A future environment task should replace the sentinel adapter with a concrete
registered adapter key and add an executor that owns interaction semantics
rather than dataloader semantics. The minimum contract is:

- `reset() -> observation`
- `step(action) -> (observation, reward, done, info)`
- `close()`

The executor should produce traceable stage results, preserve checkpoint and
training-state behaviour, and document any new callbacks or metrics it exposes.
