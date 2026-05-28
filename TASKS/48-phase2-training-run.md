# Task 48 — Phase 2 Training Run

**Status:** ⬜ pending
**Wave:** A
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Task 45 (MICRO config), Task 46 (training script, local smoke-test passed), Task 47 (data pipeline, `validate_data.py` exits 0). All 365 tests passing on the cloud machine.

## Goal

Execute the Wave A MICRO-scale training run on a rented GPU, collect probe curves at 10 checkpoints, evaluate the Wave A exit gate, and document the result for the funding application. This task is an *execution* task, not a coding task.

See `PLANNING/wave_a_phase2_plan_review.md` for the full rationale and budget analysis.

---

## Hardware

**Target:** single A100 40GB, or RTX 4090 (24GB) as a cheaper alternative.

| Provider | Instance | VRAM | Est. $/hr | Notes |
|----------|----------|------|----------|-------|
| RunPod | A100 40GB | 40 GB | ~$1.50–2.00 | Spot OK |
| RunPod | RTX 4090 | 24 GB | ~$0.40–0.70 | Use `--dtype fp16` |
| Vast.ai | A100 40GB | 40 GB | ~$1.00–1.50 | Often cheaper |

Do not rent an 8×H100 node for this run. That is the funded-run target.

**Storage:** provision ≥ 20 GB attached SSD. Data (~5 GB) + checkpoints (~5 GB) + logs.

**Estimated total cloud cost:** $20–100 depending on hardware and calendar time.

---

## Session checklist

### Setup (once, on cloud instance)

```
[ ] Clone repo, checkout branch developmental-self-awareness-curriculum
[ ] pip install -e ".[train]"
[ ] pytest -q  → all tests pass
[ ] ruff check .  → clean
```

### Data preparation

```
[ ] python scripts/prepare_lang.py  --out data/lang  --target-bytes 3_000_000_000
[ ] python scripts/prepare_vision.py --out data/vision --target-bytes 500_000_000
[ ] python scripts/prepare_math.py  --out data/math  --target-bytes 500_000_000
[ ] python scripts/prepare_code.py  --out data/code  --target-bytes 1_000_000_000
[ ] python scripts/validate_data.py --data-dir data/  → exit 0
```

### LeWM pre-training

```
[ ] python scripts/prepare_lewm.py \
      --visual-data data/vision/ \
      --out checkpoints/lewm_frozen.pt \
      --steps 1000 \
      --batch-size 16
[ ] Verify: sigreg loss converges to near-zero, recon_loss decreases
```

### Main training run

```
[ ] python scripts/train_wave_a.py \
      --scale micro \
      --data-dir data/ \
      --out-dir checkpoints/ \
      --total-bytes 5_000_000_000 \
      --checkpoint-every-bytes 500_000_000 \
      --effective-batch-bytes 262_144 \
      --micro-batch 1 \          # 4 on A100 40GB with --no-gradient-checkpointing
      --lewm-checkpoint checkpoints/lewm_frozen.pt \
      --probe-after-checkpoint \
      --dtype bf16               # fp16 on RTX 4090
```

On **A100 40GB**: can use `--micro-batch 4 --no-gradient-checkpointing` for ~30% higher throughput.
On **RTX 4090 (24GB)**: keep `--micro-batch 1` with gradient checkpointing and use `--dtype fp16`.

```
[ ] Probe smoke-check passes after checkpoint 1 (all four probes run without error)
[ ] Training continues through checkpoints 2–10
[ ] All 10 checkpoints saved
```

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
3. Per-checkpoint probe walltime ≤ 5 minutes on the cloud instance.
4. Task 44's trace summarizer produces interpretable figures from the real training trace.
5. `PLANNING/ROADMAP.md` Wave A row updated to `✅ done`.

**Recalibrated thresholds for MICRO scale** (from `PLANNING/wave_a_phase2_plan_review.md`):

| Probe | Threshold |
|-------|-----------|
| VoE `voe_separation` | ≥ 0.02 |
| Source monitoring AUC | ≥ 0.57 |
| Calibration ECE | decreasing trend |
| Trace summary | interpretable figures |

**Most likely first signal:** VoE separation. If it does not appear by checkpoint 5, continue to checkpoint 10 before drawing conclusions (same scaling-probe logic as the original plan).

---

## If exit gate is not met

Document the probe curves honestly. The null result at MICRO scale is the key input to a funding application:

- What scale did signal first appear (if at all)?
- Which probe was closest to threshold?
- What is the lower bound on data/capacity needed?

Record this in `PLANNING/wave_a_phase2_results.md` (create it). Do not speculate beyond what the curves show.

---

## If exit gate is met

The MICRO-scale developmental curves are the evidence package.

1. Update `PLANNING/ROADMAP.md` Wave A row to `✅ done`.
2. Create `PLANNING/wave_a_phase2_results.md` with the completed probe results table and the trace summary figures.
3. Do not begin Wave B planning until the human has reviewed the curves.

---

## Done when

Either the exit gate is met (with ROADMAP updated) or a null-result document is written. Both outcomes complete this task.
