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

## See also

- [Capability nodes](nodes.md)
- [Node registry](../nodes/index.md)
- [Publishing a node](../contributing/nodes.md)
