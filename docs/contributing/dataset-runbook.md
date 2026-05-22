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
```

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
