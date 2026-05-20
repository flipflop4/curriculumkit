# Versioning

Nodes are versioned from the first release. A run can pin a stage to a specific node version:

```python
curriculum.run(["vision.handwriting.mnist==1.0.0"], model=model, max_epochs=30)
```

Version pins make curriculum runs reproducible as node specs evolve.
