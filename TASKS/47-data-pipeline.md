# Task 47 — Data Pipeline

**Status:** ✅ complete
**Wave:** A
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Task 46 (training script defines the expected `data-dir` layout). Cloud storage or local disk with ≥ 10 GB free.

## Goal

Produce the four domain directories consumed by `scripts/train_wave_a.py` for the MICRO-scale run:

```
data/
  lang/        ~3 GB   FineWeb-Edu score ≥ 4 slice, raw UTF-8 bytes
  vision/      ~500 MB synthetic child-perspective frames, raw 8-bit pixel bytes
  math/        ~500 MB synthetic arithmetic/algebra, raw UTF-8 bytes
  code/        ~1 GB   CodeParrot Python slice, raw UTF-8 bytes
```

Total: ~5 GB. All files are raw byte streams — no JPEG/PNG headers, no tokenisation, no padding. The training script treats them as opaque bytes.

## Deliverables

- `scripts/prepare_lang.py`
- `scripts/prepare_vision.py`
- `scripts/prepare_math.py`
- `scripts/prepare_code.py`

Each script writes files into its target directory. Scripts are idempotent: re-running them does not corrupt existing output.

---

## Domain specs

### `lang` — FineWeb-Edu score ≥ 4

```
python scripts/prepare_lang.py --out data/lang --target-bytes 3_000_000_000
```

Use the HuggingFace `datasets` library to stream `HuggingFaceFW/fineweb-edu`. Filter to `score >= 4`. For each document: encode as UTF-8, write the raw bytes to a shard file. Shard at 100 MB per file. Stop when `--target-bytes` of raw text has been written.

Do not download the full dataset. Use streaming mode (`datasets.load_dataset(..., streaming=True)`) so only the records needed are transferred.

Dependency: `pip install datasets` (add to `pyproject.toml` under `[project.optional-dependencies]` `train`).

### `vision` — synthetic child-perspective frames

```
python scripts/prepare_vision.py --out data/vision --target-bytes 500_000_000
```

Use `probes/synthetic_physics.py` to generate synthetic video clips. Each clip is a sequence of grayscale frames at 64×64. Serialise each clip as a flat sequence of raw 8-bit pixel bytes (no headers): concatenate all frames of the clip in temporal order. Strip any metadata. Write in 100 MB shards.

If `probes/synthetic_physics.py` does not expose a generator API, add one: `generate_clips(n_clips, n_frames=8, height=64, width=64) -> Iterator[np.ndarray]` where each item is `(T, H, W)` uint8.

The BabyView dataset (or SAYCam) is the Wave B upgrade; synthetic is sufficient for Wave A.

### `math` — synthetic arithmetic and algebra

```
python scripts/prepare_math.py --out data/math --target-bytes 500_000_000
```

Generate arithmetic and algebra problems with answers as plain-text strings, encoded as UTF-8. Use only the Python standard library and `sympy` (already available in the project if not, add to `[train]` extras):

- Arithmetic (difficulty 1–2): random integers ±10000, operations `+`, `-`, `×`, `÷` with integer results. Format: `"3 + 7 = 10\n"`.
- Algebra (difficulty 3–4): single-variable linear and quadratic equations from `sympy`. Format: `"Solve x^2 - 5x + 6 = 0: x = 2, x = 3\n"`.
- Mix 50/50 by bytes.

Write in 100 MB shards until `--target-bytes` is reached.

### `code` — CodeParrot Python

```
python scripts/prepare_code.py --out data/code --target-bytes 1_000_000_000
```

Stream `codeparrot/codeparrot-clean` from HuggingFace. For each file: take the `content` field, encode as UTF-8, write raw bytes. Shard at 100 MB.

Do not use `bigcode/the-stack-v2` here unless Software Heritage S3 credentials are available. Stack v2's HuggingFace rows contain file identifiers/provenance, not inline source content, so an `HF_TOKEN` alone is not sufficient to build the code byte shard.

---

## Data validation

After running all four scripts, run:

```
python scripts/validate_data.py --data-dir data/
```

This script (also a deliverable) checks:

- Each domain directory exists and is non-empty.
- Total bytes per domain are within 20% of target.
- Each shard file is readable as raw bytes (no truncation artifacts).
- Spot-checks that `lang/` and `code/` bytes decode as valid UTF-8.
- Prints a summary table: domain, shard count, total bytes.

`validate_data.py` exits with code 0 on success, 1 on any failure. It is a prerequisite check for Task 49.

---

## Done when

- All four `prepare_*.py` scripts run to completion on the cloud machine (or any machine with internet and ≥ 10 GB disk).
- `python scripts/validate_data.py --data-dir data/` exits 0.
- `datasets` and `sympy` are listed in `pyproject.toml` under `[project.optional-dependencies]` `train`.
- `ruff check .` → clean.

## Notes

- Do not run these scripts on the local 8GB VRAM machine unless disk space is not a concern. The download volume is ~5 GB compressed from HuggingFace. Run on the cloud instance where training will happen, and keep the data on the same volume.
- The `tests/fixtures/data/` directory used by the Task 46 smoke-test contains random bytes and is not produced by these scripts. Keep them separate.
- Shard files should be named `{domain}_{shard_index:04d}.bin` inside the domain directory.
