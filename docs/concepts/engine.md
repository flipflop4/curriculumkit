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

The built-in trainer uses Adam and `CrossEntropyLoss`. Pass `trainer=` when you
need a different optimizer, loss, device policy, logging setup, or training
step.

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

## See also

- [Progression and thresholds](progression.md)
- [Callbacks](callback.md)
- [Mix stages](mix.md)
