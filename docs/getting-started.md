# Getting Started

## 1. Install

```bash
pip install curriculumkit
```

For local development:

```bash
pip install -e . torch torchvision
```

## 2. Define a PyTorch Model

```python
import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
```

## 3. Run MNIST then Fashion-MNIST

```python
import curriculumkit as curriculum

model = SimpleCNN()

results = curriculum.run(
    [
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
    ],
    model=model,
    max_epochs=30,
)
```

## 4. Inspect Stage Results

```python
for result in results:
    print(
        result.node_id,
        result.evaluation.primary_metric,
        result.evaluation.primary_score,
        result.epochs_run,
    )
```

## 5. Add a Callback

```python
def on_stage_complete(model, stage, metrics):
    print(stage, metrics["primary_score"], metrics["threshold_met"])
    return model

curriculum.run(
    ["vision.handwriting.mnist", "vision.handwriting.fashion"],
    model=SimpleCNN(),
    max_epochs=30,
    on_stage_complete=on_stage_complete,
)
```

Callbacks may return the model directly or a dict containing a `"model"` key.

## 6. Add Interleaved Practice

```python
curriculum.run(
    [
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
        curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion"),
    ],
    model=SimpleCNN(),
    max_epochs=30,
)
```
