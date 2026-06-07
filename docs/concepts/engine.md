# Curriculum Engine

The curriculum engine runs an ordered list of stages. Each stage is either a
node ID or a runtime mix created with `curriculum.mix()`.

```python
import curriculumkit as curriculum


results = curriculum.run(
    [
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
    ],
    model=model,
    train_ratio=0.8,
    progression_threshold=None,
    max_epochs=30,
)
```

For each stage, the engine loads the node spec, builds train and validation
dataloaders through the adapter registry, trains the supplied PyTorch model,
evaluates it, saves a checkpoint, and then advances if the stopping rule is met.

The built-in trainer uses Adam and `CrossEntropyLoss`. It accepts common knobs
directly:

```python
curriculum.run(
    ["vision.handwriting.mnist"],
    model=model,
    device="cpu",
    seed=7,
    lr=3e-4,
    batch_size=64,
    num_workers=2,
)
```

Pass `state=` when a run should carry a versioned `TrainingState` object. If
you omit it, the engine creates one and persists it under
`<checkpoint_root>/<run_id>/state/state.json`.

## Heterogeneous stages

A sequential curriculum can contain nodes with different input shapes and
target class counts. If the model implements `bind_stage(node_spec)`, the
built-in trainer and evaluator use the returned `StageBinding` for that stage.
This lets one model keep shared state while swapping per-node input adapters,
heads, losses, or prediction logic.

```python
class MultiStageModel(torch.nn.Module):
    def bind_stage(self, node_spec):
        return curriculum.StageBinding(
            prepare_batch=prepare_batch,
            forward=forward_for_this_node,
            optimizer_parameters=self.parameters,
        )
```

Models without `bind_stage` keep the original fallback:
`model(batch["observation"])` plus `CrossEntropyLoss`.

See [Stage binding](stage-binding.md) for the full contract and an example.

## Model factories

`model=` accepts either a model instance or a callable factory that returns one:

```python
curriculum.run(
    ["vision.handwriting.mnist", "vision.handwriting.fashion"],
    model=lambda: MyTinyTransformer(layers=4),
)
```

The current single-model engine calls the factory lazily at the first stage
that needs a model, then reuses that same instance for later stages. Future
cohort execution can call the same factory more than once to create multiple
model instances.

Pass `trainer=` when you need a fully custom training step. If you pass a custom
trainer, trainer-specific knobs such as `lr`, `loss_fn`, and
`optimizer_factory` are not applied.

```python
class Trainer:
    def __init__(self, model):
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        self.criterion = torch.nn.CrossEntropyLoss()

    def __call__(self, model, dataloader, epoch):
        model.train()
        total_loss = 0.0
        for batch in dataloader:
            self.optimizer.zero_grad()
            output = model(batch["observation"])
            loss = self.criterion(output, batch["target"])
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(dataloader)


curriculum.run(
    ["vision.handwriting.mnist"],
    model=model,
    trainer=Trainer(model),
    max_epochs=30,
)
```

The engine owns orchestration. Your model and optional trainer own model
architecture, device placement, optimizer choice, and training details.

## Introspection requirements

Developmental nodes can declare `introspection_required` in their node spec.
At the start of each stage, the engine checks those required capability names
against `curriculumkit.introspection.capabilities(model)`. If the model does
not provide every required protocol, the run raises `MissingCapabilityError`
before dataloaders or training are constructed.

This check is intentionally strict. A missing introspection capability would
make developmental metrics such as surprise, memory access, or routing traces
untrustworthy if the engine silently continued.

The engine prints and stores `engine.last_run_id` for the most recent run.
Checkpoints, traces, and resume state are grouped by that run ID.

Use `save_checkpoints`, `checkpoint_dir`, `cleanup_datasets`, and
`cache_data_root` to control disk use. See [Memory and cleanup](memory-and-cleanup.md).

Runs write a structured JSONL trace by default and can be resumed with
`resume_from=`. When a saved `TrainingState` exists, resume uses its
`completed_stages` list to skip completed stages. See
[Trace logging](trace-logging.md) and [Training state](training-state.md).

## See also

- [Progression and thresholds](progression.md)
- [Stage binding](stage-binding.md)
- [Callbacks](callback.md)
- [Memory and cleanup](memory-and-cleanup.md)
- [Trace logging](trace-logging.md)
- [Training state](training-state.md)
- [Mix stages](mix.md)
