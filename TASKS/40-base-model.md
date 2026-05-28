# Task 40 — Wave A Base Model

**Status:** ✅ Phase 1 complete · ⏳ Phase 2 deferred
**Wave:** A
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Wave 0 complete (Tasks 32–39). Read `TASKS/HANDOFF-DEVELOPMENTAL-HARNESS.md` and `PLANNING/wave_a_architecture.md`.

## Goal

Implement the Wave A base model as specified in `PLANNING/wave_a_architecture.md` §Q1–Q4: a byte-level, recurrent-depth transformer with a fine-grained sparse Mixture-of-Experts in the recurrent block, a Mamba-2 SSM stripe, BLT byte-patch I/O, and a Titans MAG persistent-memory branch. The model satisfies all six introspection protocols defined in Task 33 and exposes a `model_scale` switch so the same topology can be instantiated at "tiny" scale on local hardware or "wave_a" scale on rented GPUs.

This task delivers a model that **instantiates, forward-passes, and is probeable**. It is not trained. Training is Phase 2 (Wave A training run) and is out of scope here.

## What lives where

```
models/
  __init__.py
  config.py            # ModelScale enum, WaveAConfig, scale presets
  patcher.py           # BLT-style fixed 4-byte patcher (entropy patcher deferred)
  prelude.py           # 4-layer byte-local transformer
  loop_block.py        # MoE recurrent block (DeepSeek-V3 style, top-2 of N)
  loop.py              # 6-block recurrent core with ACT-style halting
  mamba_layer.py       # Single Mamba-2 SSM stripe
  coda.py              # 4-layer byte-local decoder
  titans_memory.py     # MAG memory: persistent MLP + contextual branch + gate
  wave_a_model.py      # The top-level model wiring all components
tests/
  test_wave_a_model.py # Smoke test: instantiate "tiny", forward pass, all six contracts return non-trivial tensors
```

## Architectural spec — what to implement

Implement what is written in `PLANNING/wave_a_architecture.md`. The structural arrangement is non-negotiable; only dimensions change between scales.

| Component | Choice | "tiny" | "wave_a" |
|-----------|--------|--------|----------|
| I/O | Fixed 4-byte patches (entropy patcher deferred — see §Q2) | 4-byte | 4-byte |
| Patch budget | per-sequence | 1024 | 1024 |
| Hidden dim | model channels | 256 | 1536 |
| Prelude | byte-local transformer | 4 layers | 4 layers |
| Loop | recurrent core blocks | 6 blocks | 6 blocks |
| MoE per loop block | top-K of N experts | top-2 of 8 | top-2 of 16 |
| MoE balancing | aux-loss-free dynamic bias | yes | yes |
| Recurrence unrolls | training-time | 4 | 8 |
| Recurrence unrolls | inference (probe-time) | 1–16 | 1–32 |
| Halting | ACT-style head wired to `SupportsConfidence` | yes | yes |
| Mamba-2 stripe | one layer after Loop, before Coda | 1 | 1 |
| Coda | byte-local decoder | 4 layers | 4 layers |
| Titans MAG persistent MLP | params | ~1M | ~10M |
| MAG gate | learned scalar per token over (core, contextual, persistent) | yes | yes |
| Total params (approx) | parameter count | ~50M | ~3B |

The dimensions above are targets; the smoke test verifies parameter count is within an order of magnitude of the target — the architecture is the load-bearing requirement, not the exact number.

## Introspection contract obligations

The model class implements **all six** `Protocol`s from `core/introspection.py`. Each must return a non-trivial (non-zero, non-random) value when given a real input:

| Protocol method | Source signal |
|---|---|
| `predict_confidence(batch)` | ACT-style halting head sigmoid output, averaged across patches |
| `estimate_surprise(observation, context)` | `‖h_t − predicted h_t‖` from the Loop's intermediate-step latent drift |
| `read_memory(query, k)` | Forward pass through the persistent-memory MLP keyed on `query` |
| `write_memory(content, provenance)` | Surprise-gated gradient step on the persistent MLP (no-op when `memory_writes_enabled=False`) |
| `route_trace()` | Most recent MoE routing decision: `{experts_active, weights, entropy}` |
| `expert_trace()` | Most recent expert ecology: `{expert_ids, utilization, spawned_this_step}` |

The model holds the most-recent routing / expert state in instance attributes, updated by the forward pass. This is how Task 44's summarizer reads them.

## Configuration

```python
from models.config import WaveAConfig, ModelScale

cfg = WaveAConfig.from_scale(ModelScale.TINY)        # local development
cfg = WaveAConfig.from_scale(ModelScale.WAVE_A)       # Phase 2 training run
cfg.memory_writes_enabled = False                      # disable persistent-MLP updates during probes
```

`memory_writes_enabled` is a configuration flag that controls whether `write_memory` actually performs a gradient step. For probe evaluation (Tasks 41–43), writes are disabled. A separate logged pass enables them.

## Library dependencies

Each component has a reference implementation referenced from the architecture doc:

- **BLT byte-patching** (`arxiv:2412.09871`): fixed 4-byte chunking only for Wave A. Implemented directly in `patcher.py` without an external dep — the entropy patcher is the next step but is explicitly deferred per `wave_a_architecture.md` §Q2.
- **Mamba-2** (`arxiv:2405.21060`): the SSM recurrence has a clean closed form (selective state-space). Implemented from scratch in `mamba_layer.py` using PyTorch primitives — the `mamba_ssm` package's CUDA kernels are a Phase 2 optimization, not a Phase 1 requirement.
- **DeepSeek-V3-style MoE with aux-loss-free balancing** (DeepSeek-V3 tech report): per-expert dynamic bias updated each step to push utilization toward uniform without an auxiliary loss term. Implemented in `loop_block.py`.
- **Titans MAG** (`arxiv:2501.00663`): persistent-memory MLP + contextual-memory branch + learned gate. The persistent MLP is updated via a surprise-gated SGD step during `write_memory`. Implemented in `titans_memory.py`.

No new third-party dependencies are added in Phase 1. The model is pure PyTorch. Phase 2 may swap individual layers (e.g., `mamba_ssm.Mamba2` for the from-scratch layer) once the curve is clean — that swap is documented in `wave_a_architecture.md` §Q1.

## Smoke test

`tests/test_wave_a_model.py` runs on CPU and verifies:

1. Tiny-scale model instantiates without error.
2. Parameter count is in the 10M–200M range (~50M target).
3. Forward pass on a batch of 2 sequences × 64 bytes returns logits of the expected shape.
4. `capabilities(model)` returns the full six-element set.
5. Each protocol method returns a non-trivial value (non-zero, finite, correct shape).
6. `route_trace()` reflects the most recent forward pass (i.e., the contents change between calls).
7. With `memory_writes_enabled=False`, `write_memory` is a no-op (persistent MLP params unchanged).
8. With `memory_writes_enabled=True`, `write_memory` perturbs the persistent MLP params.

Walltime budget: smoke test must complete in <60 seconds on a developer laptop CPU. Non-negotiable.

## Phase 1 done when

- All files listed in "What lives where" exist.
- `tests/test_wave_a_model.py` passes on CPU.
- All 338 pre-existing tests continue to pass.
- The model satisfies `isinstance(model, P)` for each of the six protocols.
- Documentation: a new `docs/concepts/wave-a-model.md` page describes the topology and the scale switch; ADR 007 records the per-component decisions that diverge from a vanilla transformer (recurrent depth, MoE, MAG, BLT patches, Mamba stripe).

## Phase 2 done when (training run, deferred)

- The `"wave_a"` scale instantiates and forward-passes on 8×H100 without OOM.
- The model trains end-to-end on ~50B bytes of FineWeb-Edu + BabyView-style visual + synthetic math + procedural code (per `wave_a_architecture.md` §Q6).
- Per-checkpoint probe walltime stays under 10 minutes on 8×H100 for each of Tasks 41–43 (`tiny`-scale budget on local hardware is also <10 min/checkpoint, by design).
- Phase 2 hardware budget: ~5,000 GPU-hours, 4–6 weeks wall-time. The probe walltime ceiling is the harness invariant; the training-loop walltime is a budget question, not a contract question.

## Commit plan

1. `models/` package skeleton + config + smoke test.
2. Concepts page + ADR 007.

## Notes for implementers

- Match the spec's topology — do not silently substitute layer order or skip components. If a spec component is impossible to land in the budget, document the conflict in this file and resolve it in the way that stays closest to the spec's intent.
- Probe code (Tasks 41–43) imports from `models.wave_a_model`. Keep the public surface stable: `WaveAModel(config)`, `model.forward(byte_ids, attention_mask=None) -> logits`, plus the six protocol methods.
- Per-step state needed by the summarizer (Task 44) lives on the model instance: `model.last_routing`, `model.last_expert_state`, `model.last_unroll_count`, `model.last_mag_gate_weights`. The summarizer reads from trace events, not from the model directly — the model is responsible for emitting these into the trace via existing helpers.
