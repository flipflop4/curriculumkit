# Wave A Base Model

The Wave A model is the first concrete model implementation on the developmental
harness. It is a byte-level, recurrent-depth transformer with a fine-grained
sparse Mixture-of-Experts in the recurrent block, a Mamba-2 SSM stripe, BLT-style
byte-patch I/O, and a Titans MAG persistent-memory branch.

The architectural decisions and their rationale are captured in
[ADR 007](../adr/007-wave-a-model-architecture.md). This page documents the
implementation.

## Topology

```
bytes
  ↓
[ Patcher (4-byte fixed patches → embeddings) ]
  ↓
[ Prelude — 4-layer byte-local transformer ]
  ↓
[ Recurrent Loop — 6-block MoE core, unrolled N times ]
        ↓ ACT halting head, latent drift per step
[ Mamba-2 SSM stripe — 1 layer ]
  ↓
[ Titans MAG — gate over (core, contextual, persistent MLP) ]
  ↓
[ Coda — 4-layer byte-local decoder ]
  ↓
byte logits
```

Each component is a separate module under `models/`. The top-level wiring lives
in `models/wave_a_model.py`.

## Scale switch

Two scales share the same topology:

- **`ModelScale.TINY`** (~50M parameters) — local development on CPU or a
  single consumer GPU. The smoke test uses an even smaller variant to keep
  CI cheap.
- **`ModelScale.WAVE_A`** (~500M active / ~3B total) — the Phase 2 training
  run on rented 8×H100 hardware.

Only dimensions change between scales; the structural arrangement is fixed.

```python
from models import ModelScale, WaveAConfig, WaveAModel

config = WaveAConfig.from_scale(ModelScale.TINY)
model = WaveAModel(config)
```

## Introspection contracts

The model implements all six protocols from `core/introspection.py`. Each
returns a non-trivial signal sourced from real model state:

| Protocol | Source signal |
|----------|---------------|
| `predict_confidence` | ACT halting-head probability, averaged across patches |
| `estimate_surprise` | Per-step latent drift `‖h_t − h_{t-1}‖` from the Loop |
| `read_memory` | Forward pass through the persistent MLP, scored against the write log |
| `write_memory` | Surprise-gated SGD step on the persistent MLP — gated by `memory_writes_enabled` |
| `route_trace` | Most recent MoE routing decision from the final Loop block |
| `expert_trace` | Aggregate utilization across all MoE blocks |

## Memory writes are off during probes

Persistent-memory writes are non-deterministic — the same probe replayed on
the same trajectory would give different answers because the MLP has updated.
Wave A handles this by running probes with `memory_writes_enabled=False` for
reproducible scoring, then optionally running a second pass with writes
enabled and logging the difference as its own developmental signal.

This follows the Wave A design decision to keep probe scoring reproducible.

## Phase 1 vs Phase 2

| | Phase 1 (this implementation) | Phase 2 (deferred — training run) |
|---|-------------------------------|-----------------------------------|
| Scale | `ModelScale.TINY` | `ModelScale.WAVE_A` |
| Hardware | Developer laptop / single consumer GPU | 8×H100 node |
| Training | None — model is instantiated only | ~5,000 GPU-hours, ~50B bytes |
| Probes | Run against random-weight checkpoints to verify they emit correct trace events | Run against real checkpoints to produce developmental curves |
| Walltime budget | Smoke test <60s on CPU | Per-checkpoint probe <10 min on 8×H100 |

The probe code (Tasks 41–44) is identical across phases. The model scale is
the only switch.
