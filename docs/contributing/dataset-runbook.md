# Dataset-Backed Runbook

The normal test suite uses mocked adapters and should not download datasets.
Use this runbook when you are ready to run dataset-backed checks manually.

Run from the repo root:

```bash
cd /home/stromboli/curriculum
source .venv/bin/activate
```

Set the dataset directory to a drive with enough space:

```bash
curriculumkit-sdk config set data_root /mnt/e/datasets
curriculumkit-sdk config show
```

Optional modality starters need extra dependencies:

```bash
pip install -e ".[text]"
pip install -e ".[audio]"
pip install -e ".[agent]"
pip install -e ".[multimodal]"   # adds datasets, transformers, pillow, av
```

## Hugging Face authentication

The following shipped nodes use Hugging Face-backed datasets or tokenizers:

- `text.classification.agnews` (`hf.ag_news`)
- `text.classification.imdb` (`hf.imdb`)
- `multimodal.caption.flickr30k.v1` (`hf.flickr30k`, plus a tokenizer from
  `transformers`)

Public Hugging Face assets may download anonymously. If a dataset/tokenizer is
gated, private, mirrored behind an organisation, or rate-limited, authenticate
before running the node:

```bash
huggingface-cli login
```

For non-interactive shells, set one of the token environment variables the
Hugging Face libraries understand:

```bash
export HF_TOKEN=hf_...
# or:
export HUGGINGFACE_HUB_TOKEN=hf_...
```

The `datasets` and `transformers` libraries automatically read the cached
login/token. Keep tokens local: do not commit token files, `.env` files,
downloaded dataset contents, or Hugging Face caches.

Nodes that ship with synthetic adapters (`cognitive.*`, `memory.*`,
`meta.*` apart from Omniglot-backed few-shot, `structural.*` apart from
the holdout demo, and all `tooluse.*`) need no extras and no downloads.
They are safe to run as part of CI smoke checks.

## Hugging Face text nodes

These nodes need the `[text]` extra and may download through Hugging Face:

```bash
pip install -e ".[text]"

curriculumkit-sdk run text.classification.agnews \
  --epochs 1 --batch-size 32 --device cpu --no-checkpoints

curriculumkit-sdk run text.classification.imdb \
  --epochs 1 --batch-size 32 --device cpu --no-checkpoints
```

Use `curriculumkit-sdk config set data_root ...` or `--cache-data-root ...` to
keep downloaded datasets on a persistent volume.

## SDK Smoke Run

This may download MNIST through torchvision:

```bash
curriculumkit-sdk run vision.handwriting.mnist --epochs 1 --batch-size 32 --device cpu --no-checkpoints
```

## Trace and List-Runs

```bash
curriculumkit-sdk run vision.handwriting.mnist vision.handwriting.fashion --epochs 1 --batch-size 32 --device cpu
curriculumkit-sdk list-runs
```

Expected result: the engine prints a run ID, writes a trace under
`~/.curriculum/checkpoints/runs/<run_id>/trace.jsonl`, and `list-runs` shows the
run summary.

Trace files may include developmental events such as `capability_check`,
`checkpoint_metric`, `routing_summary`, and `developmental_curve_point`. Treat
trace JSONL as append-only runtime evidence; do not edit it by hand. If a run is
bad, rerun it or archive the trace separately.

## Cleanup Mode

```bash
python - <<'PY'
import curriculumkit as curriculum
import torch

model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(28 * 28, 10))
curriculum.run(
    ["vision.handwriting.mnist"],
    model=model,
    max_epochs=1,
    device="cpu",
    cleanup_datasets="after_run",
    save_checkpoints="last",
)
PY
```

Expected result: the run completes, writes only the latest stage checkpoint, and
adapter cleanup runs at the end. Dataset download size depends on the selected
nodes.

## Multimodal downloads

Both multimodal nodes need the `[multimodal]` extra. Estimated disk
footprints:

- `multimodal.caption.flickr30k.v1` — Flickr30k (~4 GB).
- `multimodal.av_sync.ucf101.v1` — UCF101 (~7 GB), plus an annotation
  archive.

Use a persistent `cache_data_root` so a re-run does not redownload:

```bash
pip install -e ".[multimodal]"

curriculumkit-sdk run multimodal.caption.flickr30k.v1 \
  --device cpu --batch-size 4 --epochs 1 \
  --cache-data-root /mnt/e/datasets/multimodal

curriculumkit-sdk run multimodal.av_sync.ucf101.v1 \
  --device cpu --batch-size 2 --epochs 1 \
  --cache-data-root /mnt/e/datasets/multimodal
```

`multimodal.av_sync.ucf101.v1` returns a `dict` observation
(`{"video": Tensor, "audio": Tensor}`); the default trainer cannot
consume it as-is. Pass `trainer=` with a two-stream model — see
`examples/av_sync.py`.

## Lip-reading

The planning doc lists lip reading (LRW / LRS) as a future multimodal
node. The datasets require an academic-licence sign-off from the
University of Oxford. We do not ship an adapter today. To contribute
one, request access first and stash data under
`/mnt/e/datasets/lipreading`.

## Tool-use

`tooluse.calculator.v1`, `tooluse.shell.v1`, and `tooluse.http.v1` use
Python stdlib only (subprocess, http.server, threading). No downloads,
no extras. They are safe to invoke without prior approval:

```bash
curriculumkit-sdk run tooluse.calculator.v1 --epochs 1 --device cpu --no-checkpoints
curriculumkit-sdk run tooluse.shell.v1      --epochs 1 --device cpu --no-checkpoints
curriculumkit-sdk run tooluse.http.v1       --epochs 1 --device cpu --no-checkpoints
```

The shell node executes commands inside a fresh `tempfile.TemporaryDirectory`
with `env={"PATH": ""}` and an allowlist of seven binaries (`ls cat
mkdir touch echo rm mv`). The HTTP node binds an `http.server` to
`127.0.0.1` on an ephemeral port and tears it down on adapter cleanup.
