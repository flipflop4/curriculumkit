# curriculumkit

[![CI](https://github.com/flipflop4/curriculumkit/actions/workflows/ci.yml/badge.svg)](https://github.com/flipflop4/curriculumkit/actions/workflows/ci.yml)
[![Docs](https://github.com/flipflop4/curriculumkit/actions/workflows/docs.yml/badge.svg)](https://flipflop4.github.io/curriculumkit/)

Curriculumkit is a curriculum layer for AI training. It defines capability
nodes, dataset adapters, progression, metrics, callbacks, traces, and SDK
tooling. It is not a model framework, dataset repository, or benchmark suite.

## Why this exists

The usual AI training stack splits cleanly into a few layers: dataset hubs
(Hugging Face, torchvision), training frameworks (PyTorch, JAX), and benchmark
suites. There isn't an obvious shared layer for *how a model moves between
tasks* or for finding compatible starter datasets without hand-assembling the
same wiring each time. Curriculum work needs sequencing, threshold checks,
weight carry-forward, per-stage hooks, and adapters that know where upstream
datasets live and how to normalize them.

Curriculumkit tries to be that layer and not much more. A capability node is a
small JSON manifest describing a task: where the data comes from, how to
normalize it, what the input and target schemas look like, and what counts as
"mastery". The engine reads a sequence of nodes, trains a user-supplied model
through each, checks the threshold, and hands control back to user code at
stage boundaries. Node adapters fetch datasets from upstream sources; the repo
does not redistribute them. Model architecture, optimizer choice, and anything
that happens inside the callback stay with the user.

Node families shipped today cover symbolic reasoning, working memory, sandboxed
tool use, vision, text, audio, and agent and multimodal starter tasks. See
`docs/nodes/` for the full registry.

The `models/` directory contains experimental research models used while
developing the developmental-harness branch. They are included as working
experiments and probe targets, not as the main public API. The stable surface is
the curriculum engine, node format, adapters, metrics, callbacks, traces, and
SDK.

## Install

Clone the repository and install it in editable mode:

```bash
git clone https://github.com/flipflop4/curriculumkit.git
cd curriculumkit
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

For a minimal runtime install, use:

```bash
python -m pip install -e .
```

Optional modality extras are installed only when needed:

```bash
python -m pip install -e ".[text]"
python -m pip install -e ".[audio]"
python -m pip install -e ".[agent]"
python -m pip install -e ".[multimodal]"
```

### Hugging Face-backed nodes

Some optional nodes fetch datasets or tokenizers from Hugging Face:

- `text.classification.agnews`
- `text.classification.imdb`
- `multimodal.caption.flickr30k.v1`

Public datasets usually work without authentication, but gated datasets,
private mirrors, rate-limited environments, and some tokenizer downloads may
require a Hugging Face token. Log in once with the Hugging Face CLI:

```bash
huggingface-cli login
```

Or provide a token for the current shell:

```bash
export HF_TOKEN=hf_...
```

The `datasets` and `transformers` libraries read the cached login/token
automatically. Do not commit tokens, `.env` files, dataset caches, or downloaded
dataset contents.

### Storage location

Datasets and checkpoints default to `~/.curriculum/data` and
`~/.curriculum/checkpoints`. If your home volume is small, redirect them:

```bash
curriculumkit-sdk config set data_root /path/to/datasets
curriculumkit-sdk config set checkpoint_dir /path/to/checkpoints
```

The config file lives at `~/.curriculum/config.json`. Environment variables
(`CURRICULUMKIT_DATA_ROOT`, `CURRICULUMKIT_CHECKPOINT_DIR`) override the file.
See [Memory and cleanup](docs/concepts/memory-and-cleanup.md) for the
`cache_data_root` option, which keeps large datasets out of scratch space.

## Quick Proof

Run a no-download proof across six shipped node families: symbolic reasoning,
working memory, sandboxed tool use, quantity discrimination, temporal
periodicity, and abstract analogy.

```bash
.venv/bin/python examples/local_multimodal_poc.py --device cpu
```

Expected shape of the run:

```text
Stage 1/6 - symbolic.logic.boolean
Stage 2/6 - memory.nback.v1
Stage 3/6 - tooluse.shell.v1
Stage 4/6 - quantity.compare_counts.v1
Stage 5/6 - temporal.periodicity_detection.v1
Stage 6/6 - analogy.copycat.v1

--- Local multi-node proof complete ---
```

This is the fastest way to check that the engine can carry one model through
multiple curriculum stages without downloading data. Per-stage val accuracy
varies — some nodes hit threshold in one epoch, others train past the default
budget.

## Vision Example

This example downloads MNIST and Fashion-MNIST through `torchvision` on first
run. It trains one CNN through two vision nodes, then adds a mixed review stage
that interleaves both datasets.

```python
import torch
import torch.nn as nn

import curriculumkit as curriculum


class SimpleCNN(nn.Module):
    """Small model compatible with the MNIST and Fashion-MNIST node schemas."""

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


def on_stage_complete(model, stage_id, metrics):
    # Callbacks are where user-owned model changes can happen between stages.
    # The engine passes the current model back in and expects the model back out.
    print(f"{stage_id}: {metrics['primary_score']:.3f}")
    return model


model = SimpleCNN()

results = curriculum.run(
    [
        # Stage 1: learn a first capability node.
        "vision.handwriting.mnist",

        # Stage 2: continue training the same model on a related node.
        "vision.handwriting.fashion",

        # Stage 3: revisit both nodes through an interleaved runtime mix.
        curriculum.mix(
            "vision.handwriting.mnist",
            "vision.handwriting.fashion",
        ),
    ],
    model=model,
    train_ratio=0.8,
    progression_threshold=None,  # use each node's own threshold
    max_epochs=30,
    batch_size=32,
    device="cpu",
    on_stage_complete=on_stage_complete,
)

for result in results:
    print(
        result.node_id,
        result.evaluation.primary_metric,
        f"{result.evaluation.primary_score:.3f}",
        f"epochs={result.epochs_run}",
    )
```

The same example is available as:

```bash
.venv/bin/python examples/mnist_to_fashion.py
```

## Documentation

- [Getting Started](docs/getting-started.md)
- [Node Registry](docs/nodes/index.md)
- [Contributing](CONTRIBUTING.md)

## License

Curriculumkit source code, documentation, examples, and node metadata are
licensed under the [Apache License 2.0](LICENSE).

This repository does not redistribute third-party datasets. Capability nodes may
reference external datasets; those datasets remain under their original
licenses and terms. Each node records its upstream `dataset_source` and
`dataset_license` where available.
