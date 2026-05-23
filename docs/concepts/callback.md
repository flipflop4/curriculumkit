# Callbacks

`on_stage_complete` runs after a stage finishes. It receives the current model,
the completed stage ID, and a metrics dict derived from the stage evaluation.

```python
def on_stage_complete(model, stage, metrics):
    print(stage, metrics["primary_score"], metrics["threshold_met"])
    return model


curriculum.run(
    ["vision.handwriting.mnist", "vision.handwriting.fashion"],
    model=model,
    max_epochs=30,
    on_stage_complete=on_stage_complete,
)
```

Return the model to keep training with it. You can also return
`{"model": model}` or `{"model": model, "state": state}`. The `state` value
must be a `TrainingState` with the active run ID; the engine persists it under
the run's state directory.

The metrics dict includes the primary metric name, primary score, threshold,
whether the threshold was met, the split, and evaluation timing.

## Epoch and Run Callbacks

`on_epoch_end` runs after each validation pass:

```python
def on_epoch_end(model, stage_id, epoch, metrics):
    print(stage_id, epoch, metrics["val_metric"])
    return model
```

It has the same return contract as `on_stage_complete`: return the model or a
dict containing `"model"`.

`on_run_complete` runs on both success and failure:

```python
def on_run_complete(results, context):
    print(context["run_id"], context["error"])
```

The context dict includes `run_id`, `data_root`, `cache_data_root`,
`checkpoint_dir`, `trace_path`, and `error`.

## Chaining Stages With Different Input Schemas

MNIST and Fashion-MNIST use `[1, 28, 28]` greyscale inputs. CIFAR-10 uses
`[3, 32, 32]` RGB inputs. A model that starts with `Conv2d(1, ...)` cannot run
directly on CIFAR-10.

The callback is the place to adapt the model between stages. Because callbacks
run after a completed stage, adapt the model after Fashion-MNIST completes and
before CIFAR-10 starts.

```python
import torch
import torch.nn as nn
import curriculumkit as curriculum


class SchemaFlexibleCNN(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def adapt_for_cifar(model, stage, metrics):
    if stage == "vision.handwriting.fashion":
        # Replace the greyscale input conv with an RGB one.
        # The rest of the model is reused with its learned weights.
        model.net[0] = torch.nn.Conv2d(3, 32, kernel_size=3, padding=1)
        torch.nn.init.kaiming_normal_(model.net[0].weight)
    return model


results = curriculum.run(
    [
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
        "vision.classification.cifar10",
    ],
    model=SchemaFlexibleCNN(),
    train_ratio=0.8,
    progression_threshold=None,
    max_epochs=30,
    on_stage_complete=adapt_for_cifar,
)
```

That callback changes only the first layer. The rest of the network keeps the
weights learned from the earlier stages.

## See also

- [Progression and thresholds](progression.md)
- [CIFAR-10 node](../nodes/vision/classification.cifar10.md)
- [Getting started](../getting-started.md)
