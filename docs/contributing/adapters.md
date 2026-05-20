# Writing an Adapter

Adapters turn an external dataset into curriculumkit's sample format:

```python
{
    "observation": tensor,
    "target": target,
    "metadata": {"node_id": "...", "node_version": "...", "split": "...", "index": 0},
}
```

Register adapters in `adapters/registry.py`. Tests must use synthetic data or mocks and must not download datasets.
