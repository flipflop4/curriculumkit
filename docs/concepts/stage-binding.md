# Stage Binding

Sequential curricula can move across nodes with different observation shapes,
modalities, target spaces, and metrics. A plain PyTorch module may not know how
to consume every shape directly, so curriculumkit supports an optional
per-stage binding contract.

Models opt in by implementing `bind_stage(node_spec)` and returning a
`StageBinding`:

```python
import curriculumkit as curriculum


class MyModel(torch.nn.Module):
    def bind_stage(self, node_spec):
        ...
        return curriculum.StageBinding(
            module=self,
            prepare_batch=prepare_batch,
            forward=forward,
            optimizer_parameters=self.parameters,
        )
```

If a model does not implement `bind_stage`, the engine keeps the existing
fallback: the default trainer calls `model(batch["observation"])` and trains
with `CrossEntropyLoss`.

## Binding Fields

| Field | Purpose |
|-------|---------|
| `module` | Module to put in train/eval mode and move to the selected device. Defaults to the model. |
| `prepare_batch(batch, device)` | Converts the adapter batch into the tensors this stage needs. Defaults to moving tensors to `device`. |
| `forward(model, batch)` | Runs the stage-specific forward path. Defaults to `module(batch["observation"])`. |
| `loss_fn(output, target, batch)` | Computes the training loss. Defaults to `CrossEntropyLoss`. |
| `predict(output, batch)` | Converts raw outputs into predictions for metrics. Defaults to argmax for multi-dimensional outputs. |
| `optimizer_parameters` | Parameters for the stage optimizer. Defaults to `module.parameters()`. |

The common pattern is a shared model with a registry of input adapters and task
heads keyed by node ID:

```python
class MultiStageModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.adapters = torch.nn.ModuleDict()
        self.heads = torch.nn.ModuleDict()

    def bind_stage(self, node_spec):
        key = node_spec["id"].replace(".", "__")
        input_dim = math.prod(node_spec["input_schema"]["shape"])
        classes = node_spec["target_schema"]["classes"]

        if key not in self.adapters:
            self.adapters[key] = torch.nn.Linear(input_dim, 64)
            self.heads[key] = torch.nn.Linear(64, classes)

        def prepare_batch(batch, device):
            x = batch["observation"].to(device).float()
            return {
                "observation": x.reshape(x.shape[0], -1),
                "target": batch["target"].to(device).long(),
                "metadata": batch.get("metadata"),
            }

        def forward(model, batch):
            h = torch.relu(model.adapters[key](batch["observation"]))
            return model.heads[key](h)

        return curriculum.StageBinding(
            module=self,
            prepare_batch=prepare_batch,
            forward=forward,
            optimizer_parameters=self.parameters,
        )
```

## Boundaries

Stage binding is for sequential stages in `curriculum.run([...])`. It does not
relax `curriculum.mix()` compatibility rules: a mix still requires compatible
input schemas, target class counts, and metrics because samples from the source
nodes appear in the same dataloader batch.

Custom `trainer=` callables remain fully user-owned. The built-in trainer uses
`StageBinding`; a custom trainer can ignore it, call `model.bind_stage()`
itself, or use a completely different training loop.

## See also

- [Curriculum engine](engine.md)
- [Capability nodes](nodes.md)
- [Mix stages](mix.md)
