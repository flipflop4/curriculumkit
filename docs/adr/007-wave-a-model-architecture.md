# ADR 007 — Wave A Base Model Architecture

## Status

Accepted.

## Context

Wave 0 shipped the curriculum/model boundary as a set of optional Python
`Protocol`s. Wave A needs a concrete model that satisfies those protocols so
the developmental probes (Tasks 41–44) have something real to measure.

The architecture decisions were made in `PLANNING/wave_a_architecture.md`.
This ADR records the implementation-level decisions that diverge from a
vanilla transformer baseline, so future contributors understand *why* each
component is present and what would break if it were removed.

## Decision

The Wave A base model is a five-component synthesis:

1. **BLT-style byte I/O** — fixed 4-byte patches in Phase 1; entropy patcher
   deferred. The byte boundary is what makes `lang_bytes` developmental nodes
   tractable without a per-modality vocabulary fight.
2. **Recurrent depth Loop** — 6 blocks unrolled 4–16 times, with an ACT-style
   halting head. The unroll count is the unit of adaptive compute; the
   halting probability is what `predict_confidence` returns.
3. **Fine-grained MoE inside each Loop block** — top-2 of 8/16 experts with
   DeepSeek-V3 auxiliary-loss-free dynamic-bias balancing. The router decision
   is what `route_trace` exposes; the per-expert utilization is what
   `expert_trace` exposes.
4. **Mamba-2 SSM stripe** — one layer after the Loop, before the Coda. The
   cheap linear-time channel for long-range state. Implemented from scratch
   in pure PyTorch; the `mamba_ssm` CUDA kernel is a Phase 2 optimization.
5. **Titans MAG memory** — three-branch combiner (core, contextual,
   persistent MLP) with a learned gate. The persistent MLP is the long-term
   store; `write_memory` performs surprise-gated SGD updates; `read_memory`
   is a forward pass scored against an internal write log.

## Consequences

- The model satisfies all six introspection protocols from Task 33 with
  non-trivial signals — every probe in Wave A has something real to read.
- Adding a new probe in a later wave does not require touching the model:
  the introspection surface is stable.
- Scale switching (`ModelScale.TINY` vs `ModelScale.WAVE_A`) is a config
  parameter, not a code change. The Phase 2 training run reuses the same
  module hierarchy with different dimensions.
- Per-component complexity is high; each component is one of: a published
  paper, an open-source library, or a clearly-defined recurrence. Phase 2
  may swap individual components for kernel-fused implementations once the
  curve is clean.

## Alternatives considered

- **Pure dense transformer** — rejected. Lacks `expert_trace` and adaptive
  depth; the harness contracts it satisfies are degenerate.
- **Pure JEPA world model** — rejected. Strong for vision; fails Wave B
  `lang_bytes`. World-model evaluation lives in the LeWM backbone (Task 42),
  not the base model.
- **Pure Mamba/SSM** — rejected. Weak in-context learning; loses recurrent
  depth.
- **Pretrained model + fine-tune** — rejected. Defeats the developmental
  premise. The point is to grow the capability, not graft a probe on a
  frozen mind.
- **Use the `mamba_ssm` CUDA package as a dependency** — deferred to Phase 2.
  The from-scratch SSM is slower per-step but correct, and removes a fragile
  CUDA dependency from the Phase 1 development loop.
- **Entropy-driven BLT patcher** — deferred per `wave_a_architecture.md` §Q2.
  The fixed 4-byte patcher isolates whether early loss problems come from
  the patcher or the core; the entropy patcher is the next step once the
  base curve is clean.

## Notes

The Phase 1 implementation does no kernel fusion. Forward-pass walltime at
"tiny" scale is dominated by the Python-level MoE expert dispatch loop. This
is acceptable for Phase 1 because the model is not trained — probes only
measure outputs. Phase 2 will replace the per-expert Python loop with a
batched scatter implementation.
