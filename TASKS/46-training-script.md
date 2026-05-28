# Task 46 — Phase 2 Training Script

**Status:** ✅ complete
**Wave:** A
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Task 45 (MICRO scale config). `bitsandbytes` installable in the environment.

## Goal

Write `scripts/train_wave_a.py` — a self-contained CLI training script for the Wave A Phase 2 run. The script must run on both the local 8GB VRAM machine (for smoke-testing and debugging) and the cloud GPU (for the real 5B-byte run). Memory budget discipline is enforced by default: gradient checkpointing on, INT8 Adam on, micro-batch of 1 by default.

This task does **not** run training. It delivers the script and a fast local smoke-test (10 steps, CPU or local GPU). The actual training run is Task 49.

## Deliverables

- `scripts/train_wave_a.py` — training script (CLI entry point)
- `scripts/prepare_lewm.py` — LeWM pre-training script (wraps `models/lewm.train_lewm`)
- `pyproject.toml` — add `bitsandbytes>=0.43` as an optional dependency under `[project.optional-dependencies]` key `train`

## `scripts/train_wave_a.py` spec

The script is invoked as:

```
python scripts/train_wave_a.py \
  --scale micro \
  --data-dir /path/to/data \
  --out-dir /path/to/checkpoints \
  --total-bytes 5_000_000_000 \
  --checkpoint-every-bytes 500_000_000 \
  --effective-batch-bytes 262_144 \
  --micro-batch 1 \
  [--lewm-checkpoint /path/to/lewm_frozen.pt]
```

**Arguments:**

| Arg | Default | Notes |
|-----|---------|-------|
| `--scale` | `micro` | `tiny`, `micro`, or `wave_a` |
| `--data-dir` | required | Directory containing domain subdirectories: `lang/`, `vision/`, `math/`, `code/` |
| `--out-dir` | required | Checkpoint output directory |
| `--total-bytes` | `5_000_000_000` | Stop after this many bytes of training data |
| `--checkpoint-every-bytes` | `500_000_000` | Save a checkpoint and run probes at this cadence |
| `--effective-batch-bytes` | `262_144` | Effective batch size in bytes (gradient accumulation fills this) |
| `--micro-batch` | `1` | Sequences per forward-backward pass (keep at 1 for 8GB VRAM) |
| `--lr` | `3e-4` | Peak learning rate |
| `--lr-min` | `3e-5` | Cosine decay floor |
| `--grad-clip` | `1.0` | Max gradient norm |
| `--lewm-checkpoint` | `None` | Path to frozen LeWM weights; if omitted, VoE probe is skipped |
| `--no-gradient-checkpointing` | flag | Disable gradient checkpointing (only safe on A100 40GB+ with micro-batch ≥ 4) |
| `--probe-after-checkpoint` | flag | Run all four probes after each checkpoint (adds ~5 min per checkpoint) |
| `--steps` | `None` | Override: stop after this many gradient steps instead of `--total-bytes` |
| `--dtype` | `bf16` | `bf16` (A100/H100) or `fp16` (consumer GPUs) |

**Training loop structure:**

```python
# Pseudo-code — implement the real version
optimizer = bitsandbytes.optim.AdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr_min)

for micro_batch in data_stream:
    with torch.autocast(device_type, dtype=dtype):
        logits = model(micro_batch)
        loss = F.cross_entropy(logits, targets) / accumulation_steps
    scaler.scale(loss).backward()
    bytes_seen += micro_batch_bytes

    if accumulated_enough:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad()

    if checkpoint_due:
        save_checkpoint(model, optimizer, scheduler, bytes_seen, out_dir)
        if args.probe_after_checkpoint:
            run_probes(model, lewm, out_dir, bytes_seen)
```

**Gradient checkpointing:** wrap each `LoopBlock` in `torch.utils.checkpoint.checkpoint` when `--no-gradient-checkpointing` is not set. This cuts activation memory ~6× at ~30% throughput cost.

**Checkpoint format:** a single `.pt` file per checkpoint:
```python
{
    "bytes_seen": int,
    "step": int,
    "model_state": model.state_dict(),
    "optimizer_state": optimizer.state_dict(),
    "scheduler_state": scheduler.state_dict(),
    "config": dataclasses.asdict(model_cfg),
}
```
Name the files `ckpt_{bytes_seen:013d}.pt`. Keep the last 5; keep every 5th going back.

**Data stream:** iterate over files in `--data-dir/{lang,vision,math,code}/` as raw byte files. For each sequence: take `max_patches × patch_size` bytes (= 4096 bytes), convert to `torch.long` byte IDs. The target is the input shifted by one byte. Mix domains in the proportion `lang:vision:math:code = 60:10:10:20` by bytes (matches the data volume proportions in `PLANNING/wave_a_phase2_plan_review.md`).

**Probe invocation:** `run_probes()` calls each probe's entry point directly (not via subprocess) and writes results to `out_dir/probes/step_{step}/`. It catches exceptions per-probe so one failing probe does not abort the checkpoint. The actual entry points are:

```python
from probes.calibration import run_calibration_probe   # (model, samples, *, trace, stage, checkpoint)
from probes.voe import run_voe_probe                   # (model, lewm, possible_clips, impossible_clips, *, trace, stage, checkpoint)
from probes.source_monitoring import run_source_monitoring_probe  # (model, injected_facts, novel_facts, *, trace, stage, checkpoint)
from core.trace_summary import render_summary          # (trace_path, output_dir)
```

None of the probe modules have a `main()` function — call these directly. Each probe requires a `TraceWriter` instance (from `core.trace`) passed as `trace=`; use the same writer as the main training loop so probe events land in the same trace file.

## `scripts/prepare_lewm.py` spec

Simpler. Loads raw frame bytes from `--visual-data`, trains LeWM for `--steps` (default 1000), saves frozen weights. Uses standard `torch.optim.Adam` (LeWM is trained once; no need for INT8 here).

```
python scripts/prepare_lewm.py \
  --visual-data /path/to/vision/ \
  --out /path/to/checkpoints/lewm_frozen.pt \
  --steps 1000 \
  --batch-size 16
```

## Local smoke-test (required before Task 49)

Run on the local machine to confirm the script executes without error:

```
python scripts/train_wave_a.py \
  --scale micro \
  --data-dir tests/fixtures/data \
  --out-dir /tmp/wave_a_smoke \
  --steps 10 \
  --micro-batch 1 \
  --effective-batch-bytes 16384
```

The test fixtures must contain at least one small file per domain directory (can be random bytes; the training loop treats all bytes equally). The script must reach step 10, save a checkpoint, and exit cleanly.

Add a test: `tests/test_train_script.py` — runs the smoke-test invocation above using `subprocess.run` and asserts exit code 0 and that a checkpoint file exists in `/tmp/wave_a_smoke`.

## Done when

- `scripts/train_wave_a.py` runs the 10-step smoke-test on local hardware (CPU or 8GB GPU) without OOM or error.
- `scripts/prepare_lewm.py` runs a 5-step smoke-test without error.
- `bitsandbytes` is listed in `pyproject.toml` under `[project.optional-dependencies]` `train`.
- `tests/test_train_script.py` passes.
- `pytest -q` → all tests pass.
- `ruff check .` → clean.

## Notes

- `bitsandbytes` supports CUDA only; on CPU it falls back silently to fp32 Adam. The smoke-test will use the CPU fallback — that is fine for verification.
- Do not add `bitsandbytes` to the core `[project.dependencies]` — it has CUDA build requirements that would break CPU-only installs. Use `pip install curriculumkit[train]` for GPU environments.
- The data stream does not need shuffling within a domain at this stage. Cross-domain interleaving (the 60:10:10:20 ratio) is the only shuffle that matters for Wave A.
