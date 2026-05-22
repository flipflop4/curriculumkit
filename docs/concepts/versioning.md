# Versioning

Every node has a version. A run can pin a stage to a specific version:

```python
curriculum.run(
    [
        "vision.handwriting.mnist==1.0.0",
        "vision.handwriting.fashion==1.0.0",
    ],
    model=model,
    max_epochs=30,
)
```

Version pins make experiments reproducible. If a node spec changes later, a
pinned run still declares exactly which node contract it used. Treat this like a
small `package-lock.json` for curriculum stages: unpinned IDs follow the current
node spec, while pinned IDs document the exact version used in an experiment.

Use pins in papers, benchmarks, regression tests, and comparisons between
curriculum orderings.

## Additive schema changes

Adding a new **optional** top-level field to `nodes/schema.json` (for example
the taxonomy `category`, `phase`, and `pressures` fields) is considered
additive and does **not** require a node version bump. Older runs that never
referenced the field stay reproducible, and the schema still validates nodes
that omit the new field. Bump the node version only when a change alters
semantics that an existing run could observe: dataset adapter, transforms,
input/target schema, task, evaluation metric or threshold, or any required
field.

## See also

- [Capability nodes](nodes.md)
- [Node registry](../nodes/index.md)
- [Publishing a node](../contributing/nodes.md)
