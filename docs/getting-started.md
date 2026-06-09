# Getting Started

This page is a complete first run from a local clone. It installs
curriculumkit in editable mode, defines a small CNN, trains it on MNIST,
carries the same weights into Fashion-MNIST, then adds an interleaved practice
stage.

## Install

Use this if you want to run/import curriculumkit

```bash
git clone https://github.com/flipflop4/curriculumkit.git
cd curriculumkit
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

For local development - including tests, linting and docs tooling - install the development extras:

```bash
python -m pip install -e ".[dev]"
```

The examples below download MNIST and Fashion-MNIST through `torchvision` on
first use.

## Optional Hugging Face Setup

The first run below does not use Hugging Face. Some shipped optional nodes do:

- `text.classification.agnews`
- `text.classification.imdb`
- `multimodal.caption.flickr30k.v1`

Install the relevant extra before running those nodes:

```bash
python -m pip install -e ".[text]"        # AG News, IMDB
python -m pip install -e ".[multimodal]"  # Flickr30k caption node
```

Public Hugging Face datasets often download without authentication. If a
dataset or tokenizer is gated, private, or rate-limited, authenticate before
running it:

```bash
huggingface-cli login
# or, for the current shell:
export HF_TOKEN=hf_...
```

Never commit Hugging Face tokens, `.env` files, dataset caches, or downloaded
dataset contents.

## Define A Model

Use this model exactly for the MNIST and Fashion-MNIST stages. Both nodes use
`[1, 28, 28]` greyscale images and 10 target classes.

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

## Run Two Stages

Create `run_curriculum.py` with the `SimpleCNN` definition above, then add this
run block below it:

```python
import curriculumkit as curriculum


model = SimpleCNN()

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

print("\n--- Run complete ---")
for result in results:
    print(
        result.node_id,
        result.evaluation.primary_metric,
        f"{result.evaluation.primary_score:.4f}",
        f"epochs={result.epochs_run}",
    )
```

Run it:

```bash
python run_curriculum.py
```

## Understand The Output

A run prints one block per stage:

```text
[curriculumkit] Starting run — 2 stage(s)

Stage 1/2 — vision.handwriting.mnist
  Epoch  1/30 | loss: 0.4127 | val_accuracy: 0.9312  ✓ threshold met (0.92)
  Completed in 1 epochs.

Stage 2/2 — vision.handwriting.fashion
  Epoch  1/30 | loss: 0.7038 | val_accuracy: 0.8124
  Epoch  2/30 | loss: 0.4451 | val_accuracy: 0.8845  ✓ threshold met (0.88)
  Completed in 2 epochs.
```

`Starting run` shows how many stages will run. `Stage 1/2` is the current node.
Each epoch line reports training loss and the node's primary validation metric.
`threshold met` means the stage reached the node threshold and the engine can
advance. If a stage never reaches the threshold, it stops at `max_epochs`.

## Add A Callback

Callbacks run after each completed stage. They receive the model, the completed
stage ID, and a metrics dict. Return the model to continue with the same or
modified model.

```python
def on_stage_complete(model, stage, metrics):
    print(f"\n  >> Stage '{stage}' complete")
    print(f"     accuracy : {metrics['primary_score']:.4f}")
    print(f"     threshold: {metrics['threshold']:.4f}  met={metrics['threshold_met']}")
    return model


results = curriculum.run(
    [
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
    ],
    model=SimpleCNN(),
    train_ratio=0.8,
    progression_threshold=None,
    max_epochs=30,
    on_stage_complete=on_stage_complete,
)
```

Callbacks may also return `{"model": model}`. That form is accepted for forward
compatibility with richer training state.

## Add A Mix Stage

`curriculum.mix()` creates a runtime stage that interleaves compatible nodes.
MNIST and Fashion-MNIST are compatible because they share the same input and
target schema.

```python
results = curriculum.run(
    [
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
        curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion"),
    ],
    model=SimpleCNN(),
    train_ratio=0.8,
    progression_threshold=None,
    max_epochs=30,
    on_stage_complete=on_stage_complete,
)
```

The mixed stage appears as a third stage in the output. Its ID is deterministic
from the source node IDs, and its threshold is derived from the source nodes.

## Chain Different Shapes

Sequential curricula are not limited to nodes with matching schemas. If your
model implements `bind_stage(node_spec)`, the built-in trainer can use a
different adapter/head for each node while keeping the same model object across
the run:

```python
class MultiStageModel(torch.nn.Module):
    def bind_stage(self, node_spec):
        input_dim = math.prod(node_spec["input_schema"]["shape"])
        classes = node_spec["target_schema"]["classes"]
        ...
        return curriculum.StageBinding(
            prepare_batch=prepare_batch,
            forward=forward_for_this_node,
            optimizer_parameters=self.parameters,
        )
```

This is the path for curricula that move from vision tasks into symbolic,
memory, resource, recovery, or other node families. See
`examples/heterogeneous_stage_binding.py` for a runnable synthetic example that
uses no dataset downloads.

## Next Steps

Read the core concepts when you need to change how a run behaves. Use the node
registry to see the shipped nodes. Use the contributing guide when you want to
publish a new node.

## See also

- [Capability nodes](concepts/nodes.md)
- [Stage binding](concepts/stage-binding.md)
- [Callbacks](concepts/callback.md)
- [Node registry](nodes/index.md)
