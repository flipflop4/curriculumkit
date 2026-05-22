# Writing An Adapter

Write a new adapter when a dataset cannot be exposed through an existing
registered adapter such as `torchvision.mnist`, `torchvision.fashionmnist`, or
`torchvision.cifar10`.

Adapters convert an external dataset into curriculumkit samples:

```python
from adapters.base import BaseAdapter, Sample


class MyDatasetAdapter(BaseAdapter):
    def get_dataset(self, split: str):
        ...

    def get_dataloader(self, split: str, batch_size: int = 32, shuffle: bool = True):
        ...

    def get_sample(self, split: str, index: int) -> Sample:
        dataset = self.get_dataset(split)
        observation, target = dataset[index]
        return Sample(
            observation=observation,
            target=target,
            metadata={
                "node_id": self.node_spec["id"],
                "node_version": self.node_spec["version"],
                "split": split,
                "index": index,
            },
        )
```

`get_dataset()` returns a `torch.utils.data.Dataset`. `get_dataloader()` returns
a `torch.utils.data.DataLoader`. `get_sample()` returns one `Sample` with the
metadata fields shown above.

Register the adapter in `adapters/registry.py` so node specs can reference it:

```python
ADAPTER_REGISTRY = {
    "my.dataset": MyDatasetAdapter,
}
```

Use `adapters/torchvision_adapter.py` as the reference implementation. Tests for
adapters should use synthetic data or mocks and must not download real datasets.

## Adding a transform

Transforms are declared in node JSON under `transforms` and resolved by
`adapters.transforms.resolve_transforms()`. The registry lives in
`adapters/transforms.py`:

```python
TRANSFORM_REGISTRY = {
    "normalize_0_1": _to_float_tensor,
    "resize_28x28": lambda: transforms.Resize((28, 28)),
    "normalize_mean_std": _normalize_mean_std,
    # ...
}
```

To add a new transform, register a factory callable that returns a torchvision
transform (or any callable that takes one sample and returns one sample). The
factory may take keyword arguments to support parameterised use.

Nodes may list transforms in either form:

```json
"transforms": ["normalize_0_1", "resize_28x28"]
```

```json
"transforms": [
  "random_horizontal_flip",
  {"name": "normalize_mean_std", "mean": [0.5], "std": [0.5]}
]
```

String entries call the factory with no arguments. Object entries require a
`name` key and forward every other key as a keyword argument to the factory.
Unknown names or unknown kwargs raise `ValueError`. See
[Transforms reference](../concepts/transforms.md) for the full list of
registered keys.

## See also

- [Publishing a node](nodes.md)
- [Capability nodes](../concepts/nodes.md)
- [Node registry](../nodes/index.md)
