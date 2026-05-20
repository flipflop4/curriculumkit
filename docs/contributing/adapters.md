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

## See also

- [Publishing a node](nodes.md)
- [Capability nodes](../concepts/nodes.md)
- [Node registry](../nodes/index.md)
