# Task 48 — Phase 2 Training Run

**Status:** ⬜ pending
**Wave:** A
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Task 45 (MICRO config), Task 46 (training script, local smoke-test passed), Task 47 (data pipeline, `validate_data.py` exits 0). All 375 tests passing.

## Goal

Execute the Wave A MICRO-scale training run locally, collect probe curves at 10 checkpoints, evaluate the Wave A exit gate, and record the result. This task is an *execution* task, not a coding task.

See `PLANNING/wave_a_phase2_plan_review.md` for the full rationale.

---

## Hardware

**Target:** local RTX 2080 Max-Q (8 GB VRAM, Turing / compute capability 7.5).

Key constraints:
- Turing does **not** have native bf16 tensor cores — use `--dtype fp16` throughout.
- 8 GB VRAM: keep `--micro-batch 1` with gradient checkpointing on.
- Estimated memory footprint at MICRO + fp16 + grad_ckpt + INT8 Adam: ~1.4–1.5 GB active, well within budget.
- INT8 Adam (bitsandbytes) is supported on compute capability ≥ 7.5 ✓.

Estimated wall time for 5B bytes at MICRO scale on a 2080 Max-Q is longer than a data-centre A100, but the run is self-contained and can be interrupted and resumed from any checkpoint (the script saves `optimizer_state` and `scheduler_state`).

---

## Session checklist

### Verify environment

```
[ ] pytest -q  → 375 tests pass
[ ] ruff check .  → clean
[ ] nvidia-smi  → RTX 2080 Max-Q, 8192 MiB
```

### Data preparation (run once; ~5 GB on disk)

```
[ ] python scripts/prepare_lang.py  --out data/lang  --target-bytes 3_000_000_000
[ ] python scripts/prepare_vision.py --out data/vision --target-bytes 500_000_000
[ ] python scripts/prepare_math.py  --out data/math  --target-bytes 500_000_000
[ ] python scripts/prepare_code.py  --out data/code  --target-bytes 1_000_000_000
      (streams codeparrot/codeparrot-clean; no HF_TOKEN or AWS key required)
[ ] python scripts/validate_data.py --data-dir data/  → exit 0
```

### LeWM pre-training

```
[ ] python scripts/prepare_lewm.py \
      --visual-data data/vision/ \
      --out /mnt/e/checkpoints/lewm_frozen.pt \
      --steps 1000 \
      --batch-size 16 \
      --frame-size 64
[ ] Verify: recon_loss decreases over 1000 steps
```

### Main training run

```
python scripts/train_wave_a.py \
  --scale micro \
  --data-dir /mnt/e/wave_a_data/ \
  --out-dir /mnt/e/checkpoints/ \
  --total-bytes 5_000_000_000 \
  --checkpoint-every-bytes 500_000_000 \
  --effective-batch-bytes 262_144 \
  --micro-batch 1 \
  --lewm-checkpoint /mnt/e/checkpoints/lewm_frozen.pt \
  --probe-after-checkpoint \
  --dtype fp16
```

Note: `--no-gradient-checkpointing` is **not** set. Keep gradient checkpointing on for the 8 GB VRAM budget.

```
[ ] Probe smoke-check passes after checkpoint 1 (all four probes run without error)
[ ] Training continues through checkpoints 2–10
[ ] All 10 checkpoints saved in checkpoints/
```

### Resuming after interruption

The checkpoint files contain full optimizer and scheduler state. To resume:

```
# Find the latest checkpoint:
ls -t checkpoints/ckpt_*.pt | head -1

# The script currently runs from scratch — to resume, re-run with --steps calculated
# from remaining bytes. Example: if ckpt_0001500000000.pt is the latest,
# 3.5B bytes remain; set --total-bytes 5_000_000_000 and the script will
# continue past already-saved checkpoints (they won't be overwritten; the
# byte counter drives the checkpoint cadence, so pick up the data stream
# from where it left off by re-running with the same seed — the RNG state
# is deterministic from seed=42 and the bytes-seen counter drives stopping).
```

Proper resume support (loading checkpoint and continuing) is a Task 49 enhancement if needed; for now, re-running from scratch is safe because the data stream is deterministic and the script's stopping condition is bytes-seen.

---

## Probe results log

Record the key metric from each probe at each checkpoint. Update this table as training progresses.

| Checkpoint | Bytes seen | ECE (↓) | VoE sep (↑) | Src AUC (↑) | Trace figs |
|------------|-----------|---------|------------|------------|------------|
| 1 | 500M | — | — | — | — |
| 2 | 1B | | | | |
| 3 | 1.5B | | | | |
| 4 | 2B | | | | |
| 5 | 2.5B | | | | |
| 6 | 3B | | | | |
| 7 | 3.5B | | | | |
| 8 | 4B | | | | |
| 9 | 4.5B | | | | |
| 10 | 5B | | | | |

---

## Exit gate

Phase 2 is complete when **all** of the following are true:

1. All four probes run end-to-end without error on at least one trained MICRO checkpoint.
2. **At least one probe** shows a monotonic or step-change signal over checkpoints, distinguishable from the random-weight baseline.
3. Per-checkpoint probe walltime ≤ 5 minutes.
4. Task 44's trace summarizer produces interpretable figures from the real training trace.
5. `PLANNING/ROADMAP.md` Wave A row updated to `✅ done`.

**Recalibrated thresholds for MICRO scale** (from `PLANNING/wave_a_phase2_plan_review.md`):

| Probe | Threshold |
|-------|-----------|
| VoE `voe_separation` | ≥ 0.02 |
| Source monitoring AUC | ≥ 0.57 |
| Calibration ECE | decreasing trend |
| Trace summary | interpretable figures |

**Most likely first signal:** VoE separation. If it does not appear by checkpoint 5, continue to checkpoint 10 before drawing conclusions.

---

## If exit gate is not met

Document the probe curves honestly in `PLANNING/wave_a_phase2_results.md` (create it). Record what scale did signal first appear (if at all), which probe was closest, and the implied lower bound on data/capacity. Do not speculate beyond what the curves show.

---

## If exit gate is met

1. Update `PLANNING/ROADMAP.md` Wave A row to `✅ done`.
2. Create `PLANNING/wave_a_phase2_results.md` with the completed probe results table and trace summary figures.
3. Do not begin Wave B planning until the human has reviewed the curves.

---

## Done when

Either the exit gate is met (with ROADMAP updated) or a null-result document is written. Both outcomes complete this task.
