# Transfer accounting

Curriculum experiments routinely compare a *scaffolded* run (one or more
upstream stages followed by a target) against a *cold* run (target only).
The natural metric is the score on the target after each run.

This page describes two confounds the curriculum layer cannot remove for you
and the controls that make a transfer claim honest. The empirical anchor is a
quantity-modality probe run from `my_experiments/` — the details are below.

## Two confounds you must control

### 1. Target compute

Scaffolded runs spend training cycles on upstream stages before they ever see
the target. With `max_epochs` held constant per stage, a `[A, B, C, target]`
ladder gives the target one allotment of gradient steps; a `[target]` run
gives it the same allotment. They are not compute-matched on *the target*,
only on the target *budget*.

If the target benefits from additional training — which is almost always true
when the cold run sits below threshold — then any apparent transfer effect
mixes "scaffolds helped" with "the target stage finished sooner because the
scaffold did not consume target compute".

**Control:** report the score for each scaffold condition alongside a
**compute-matched cold** run. The simplest construction is to repeat the
target stage so its total epochs equal the scaffolded run's target epochs.
With `curriculumkit.spiral` or by listing the target twice you can match the
target-side compute directly:

```python
curriculum.run([target, target], model=cold_model, max_epochs=4)
# ...vs...
curriculum.run([*scaffolds, target, target], model=scaffolded_model, max_epochs=4)
```

If the matched-cold run beats the scaffold, the curriculum has cost you
target compute. If they tie, the scaffolds were neutral. Only when the
scaffolded run beats the matched cold does the curriculum carry positive
transfer signal.

### 2. Learner capacity

Shared-trunk architectures with too few parameters cannot hold both the
scaffold's representation and the target's representation. Negative-transfer
results from a starved trunk are not curriculum signal — they are a model
specification.

**Control:** sweep the trunk width on the same conditions. If the gap between
cold and scaffolded shrinks toward zero as the trunk grows, the prior
"negative transfer" was capacity-bound. The curriculum did not break the
representation; the representation never had room for both objectives.

## Worked example: quantity scaffolds

The runs below come from `my_experiments/quantity_consolidation_bridge.py`
and `my_experiments/quantity_capacity_scan.py`, both on
`quantity.ordinal_vs_cardinal.v1`. The model is the shared-trunk
`DenseQuantityModel` from `my_experiments/quantity_architecture_probe.py`.
Three seeds, four epochs per stage, CUDA.

**Compute control** (`hidden_dim=96`):

| Condition | Stages | Target epochs | Mean accuracy | Threshold met (≥ 0.5) |
|-----------|--------|---------------|---------------|-----------------------|
| `cold`                       | target               | 4 | 0.468 | 0/3 |
| `cold_double`                | target × 2           | 8 | **0.522** | **3/3** |
| `mode_broad`                 | 6 scaffolds + target | 4 | 0.313 | 0/3 |
| `mode_broad_double_target`   | 6 scaffolds + target × 2 | 8 | 0.492 | 2/3 |
| `mode_broad_revisit`         | 5 scaffolds + spiral(mode, target, revisits=1) | 8 | 0.475 | 1/3 |

A naive read of `cold` vs `mode_broad` says the scaffolds destroy transfer
(-0.155 absolute, -0.33 relative). The compute-matched read — `cold_double`
vs `mode_broad_double_target` — says the scaffolds cost about 0.03 absolute
at matched target compute. The curriculum-layer revisit pattern
(`mode_broad_revisit`) does not improve over `mode_broad_double_target`.

**Capacity control** (`mode_broad`, 4 target epochs):

| `hidden_dim` | `cold` | `mode_broad` | Gap |
|--------------|--------|--------------|-----|
| 96  | 0.468 | 0.313 | 0.155 |
| 192 | 0.565 | 0.426 | 0.139 |
| 384 | 0.593 | 0.561 | **0.032** |

At `hidden_dim=384` the *unmatched* negative-transfer gap is within 1σ of
zero. The shared trunk had been too small to hold both representations at
the original width.

**Combined compute + capacity control** (`hidden_dim=384`, three seeds,
four epochs per stage):

| Condition | Target epochs | Mean accuracy | Threshold met |
|-----------|---------------|---------------|---------------|
| `cold`                     | 4 | 0.593 | 3/3 |
| `cold_double`              | 8 | **0.666** | 3/3 |
| `mode_broad`               | 4 | 0.561 | 3/3 |
| `mode_broad_double_target` | 8 | 0.599 | 3/3 |

With both controls active, the scaffolds carry a clean residual cost of
about 0.067 (≈ 3 σ separation). The cost did not shrink with capacity —
it became easier to measure once the trunk had room and the comparison was
fair. The intuition: at the smaller width both runs were trunk-bottlenecked
and the gap was compressed; at width 384 the cold run can fit the target
nearly optimally and the scaffolded run carries its scaffold-induced
initial-condition perturbation through the matched compute budget without
fully catching up.

The headline finding for this task pair is therefore not "the scaffolds
collapse the target" (compute artefact) and not "the scaffolds are
neutral with capacity" (true only at matched-trunk *unmatched* compute),
but: *at every honest control point, the scaffold-trained model finishes
behind a compute-matched cold run.*

## Cross-target check: is the cost task-specific?

The same controlled comparison on two other synthetic pairs
(`my_experiments/cross_target_transfer_probe.py`, three seeds, four epochs
per stage, `DenseQuantityModel`):

**Memory pair.** `scaffold = memory.delayed_recall.v1`, target =
`memory.nback.v1`. The target trains to ceiling under every condition at
both widths (0.974 → 1.000), so the test bottoms out. No measurable cost
*or* benefit at controlled comparison points.

**Temporal pair.** `scaffolds = temporal.periodicity_detection.v1 +
temporal.tempo_invariance.v1`, target = `temporal.next_event_prediction.v1`.
The target sits around 0.62 and never saturates, so the test has headroom.

| `hidden_dim` | `cold` | `cold_double` | `scaffold` | `scaffold_double_target` |
|--------------|--------|---------------|------------|--------------------------|
| 96  | 0.617 | 0.629 | 0.617 | 0.624 |
| 384 | 0.622 | 0.615 | 0.609 | 0.620 |

At matched compute and matched capacity the gaps are within 1σ in every
direction. Under controls, the temporal scaffolds neither help nor hurt
the target.

Two takeaways tighten the protocol:

1. The quantity result is real but task-specific, not a universal rule.
   Always run the controls on the new pair before assuming any direction
   of transfer.
2. Pick targets that have *headroom* under the cold control. A
   target that trains to ceiling (memory.nback in this setup) makes the
   transfer test uninformative — neither positive nor negative effects
   can be measured against a saturated baseline.

## Detecting positive transfer

The same protocol detects positive transfer where it exists. Tested on the
analogy family with `scaffold = analogy.induction_rule_from_examples.v1`:

**Target = `analogy.copycat.v1`** (threshold 0.6):

| `hidden_dim` | `cold` | `cold_double` | `scaffold` | `scaffold_double_target` | Matched-cold gap |
|--------------|--------|---------------|------------|--------------------------|------------------|
| 96  | 0.315 | 0.547 | 0.377 | **0.679** | **+0.132** |
| 384 | 0.595 | 0.750 | 0.717 | **0.845** | **+0.095** |

At hd=96 the cold-only run never crosses the 0.6 threshold under either
compute budget (0/3 seeds), while `scaffold_double_target` crosses it on
3/3 seeds. The matched-cold gap is roughly 4 σ over three seeds.

**Target = `analogy.scan.v1`** (threshold 0.6):

| `hidden_dim` | `cold` | `cold_double` | `scaffold` | `scaffold_double_target` | Matched-cold gap |
|--------------|--------|---------------|------------|--------------------------|------------------|
| 96  | 0.846 | 0.884 | 0.875 | 0.965 | +0.081 |
| 384 | 0.870 | 0.973 | 0.901 | 0.987 | +0.014 |

Same direction, smaller gap. At hd=384 the cold control approaches
ceiling, which compresses the measurable improvement (see the headroom
takeaway above).

**Target = `causal.intervention.v1`** (threshold 0.55, included for
contrast): neutral at every controlled cell (matched gap within ±0.012),
even though the cold run only narrowly meets threshold. Conceptually
plausible curriculum prerequisites are not automatically operational
ones — they still have to clear the controlled comparison.

Three transfer regimes show up cleanly under the same protocol:

| Regime | Example | Compute-matched, capacity-matched gap |
|--------|---------|---------------------------------------|
| Residual cost | quantity scaffolds → ordinal_vs_cardinal | −0.067 |
| Neutral | temporal, causal | within ±0.02 |
| Positive transfer | analogy.induction_rule → analogy.copycat | +0.095 |

The headline is: it is the *controlled* gap, not the naive one, that
distinguishes the three regimes — and the same one-line protocol gets you
to the right column for each pair.

## Third confound: scaffold *content*

Compute and capacity controls are necessary but still not sufficient. The
analogy positive-transfer cell above was framed as "the related scaffold
helps", but does the *content* of the scaffold actually matter, or would
any single pre-training stage of equal compute do the same thing?

Same target (`analogy.copycat.v1`), same target compute (`× 2`), same
seeds. The only thing that varies is which one upstream stage the model
sees first:

| `hidden_dim` | `cold_double` | analogy scaffold | quantity scaffold | memory scaffold |
|--------------|---------------|------------------|-------------------|-----------------|
| 96  | 0.547 | 0.679 (+0.132) | 0.640 (+0.093) | 0.631 (+0.084) |
| 384 | 0.750 | 0.845 (+0.095) | 0.806 (+0.057) | **0.862 (+0.112)** |

(`analogy = analogy.induction_rule_from_examples.v1`, `quantity =
quantity.subitizing.v1`, `memory = memory.delayed_recall.v1`.)

All three scaffolds beat the compute-matched cold control by roughly
+0.1, regardless of conceptual relatedness to the target. At hd=384 the
*memory* scaffold actually edges out the analogy one. The earlier
"+0.095 positive transfer for the analogy ladder" reading is not about
content — it is a generic warmup gain: the shared trunk arrives at the
hard target with non-random weights, and any single moderately-difficult
synthetic pre-training stage of equal compute delivers similar lift.

**Control to add to the protocol:** pair each scaffold against a
matched-budget unrelated-content scaffold (a single stage from a
different modality, picked for similar input dimensionality and target
class count). If the related scaffold does not beat the unrelated one,
the curriculum-content claim has not cleared its third confound — what
you measured was warmup, not transfer.

The three-regime table above should therefore be read with this caveat:
the analogy `copycat` "positive transfer" cell, once the
unrelated-scaffold control is added, is best described as *warmup-class
positive*, not *content-driven positive*.

The same content ablation applied to two other analogy targets exposes
the rest of the picture (target `analogy.scan.v1`, threshold 0.6). Tightened
to seven seeds at hd=96:

| condition | mean | std | gap to `cold_double` | gap to best unrelated |
|-----------|------|-----|----------------------|-----------------------|
| `cold_double` | 0.873 | 0.012 | — | — |
| quantity scaffold | 0.909 | 0.025 | +0.036 | — |
| memory scaffold | 0.926 | 0.006 | +0.053 | — |
| **analogy scaffold** | **0.949** | 0.020 | **+0.076** | **+0.023** (~3 σ) |

At hd=384 every condition approaches ceiling (`cold_double` 0.973,
scaffolds 0.987 – 0.993) and the distinction disappears — the headroom
takeaway again. The hd=96 row is what content-driven positive transfer
looks like once it has cleared all three confounds: the related
analogy scaffold delivers about +0.08 over compute-matched cold, of
which +0.05 is the generic warmup gain available from any of the three
scaffolds, and the residual +0.023 is the content gain. The three-seed
spot estimate of the content gap was twice as large (+0.041) and
shrank toward the unrelated baseline as the sample grew — typical
regression. Always plan seed counts knowing the content gap is usually
the smallest signal in the experiment.

The third target, `analogy.raven.v1` (threshold 0.55), is uninformative
in the opposite direction: every condition sits at 0.28 – 0.42, none
crosses threshold at the budget, and the scaffolded conditions do not
beat `cold_double` at hd=384 — they may even cost slightly. A target the
learner cannot fit at all under any condition cannot demonstrate
transfer; raise capacity or compute (or pick an easier target) before
running the protocol.

### Replication attempt

Re-running the same ablation on
`temporal.polyrhythm.v1` with
`temporal.periodicity_detection.v1` as the related scaffold (the obvious
sub-skill candidate) does *not* reproduce the content effect at either
width (5 seeds):

| `hidden_dim` | `cold_double` | related (periodicity) | quantity (unrelated) | memory (unrelated) |
|--------------|---------------|----------------------|----------------------|---------------------|
| 96  | 0.914 | 0.906 | 0.891 | 0.913 |
| 384 | 0.916 | 0.900 | 0.912 | 0.906 |

Every scaffolded condition sits 0 – 0.03 *below* `cold_double` at both
widths, and the related scaffold does not beat the unrelated ones. On
this battery the scan@hd=96 content effect is currently a sample size
of one. A protocol that has cleared every confound on one cell still
needs replication on a second comparable pair before "the curriculum
content carries the transfer signal" generalises. Treat any content-
driven positive transfer claim as a *task-specific* finding until a
second pair lands.

## The full regime ladder

The same protocol, applied across the synthetic battery, distinguishes
five outcomes:

| Regime | Example pair | Compute-matched gap | Unrelated-scaffold control |
|--------|--------------|---------------------|----------------------------|
| Cold-saturated | memory.delayed_recall → memory.nback | 0.000 (ceiling) | n/a |
| Cold-bottomed | analogy.raven (any scaffold) | ≤ 0 | n/a |
| Neutral | temporal.* → next_event_prediction; causal.* → intervention | within ±0.02 | tied with related |
| Residual cost | quantity ladder → ordinal_vs_cardinal | −0.067 | n/a |
| Warmup-class positive | analogy.induction_rule → analogy.copycat | +0.095 | tied with unrelated |
| Content-driven positive | analogy.induction_rule → analogy.scan @ hd=96 | +0.076 | **+0.023 over best unrelated** (~3 σ, 7 seeds) |

Only the last row clears every confound on this battery. Any transfer
claim that has not been tested against compute, capacity, *and*
unrelated-scaffold content controls cannot place itself in the right row.

## Practical protocol

When you want to claim positive (or negative) transfer for a curriculum
condition, report at minimum:

1. The cold condition at the same target-epoch count as the scaffolded run.
2. The scaffolded condition with a matched-cold compute control listed
   next to it.
3. At least one capacity sweep point above the smallest trunk that
   exhibits the effect.
4. Mean and spread across at least three seeds for every reported cell.

A transfer claim that does not beat its compute-matched cold control and
does not survive a capacity sweep is a claim about the budget, not the
curriculum. Conversely, a negative-transfer claim that vanishes under
those controls was a budget claim too, and the curriculum may have been
mildly costly all along — visible only once both confounds are removed.

## Reproduce locally

A small runnable backing for the protocol lives at
`examples/transfer_accounting_demo.py`. It uses a tiny shared-trunk MLP
and prints both the naive and compute-matched gaps so the size of the
budget confound is visible at a glance. Three pairs ship by default,
one per regime in the docs:

```bash
# neutral transfer (temporal pair)
.venv/bin/python examples/transfer_accounting_demo.py --pair temporal --device cpu --seeds 2

# warmup-class positive (analogy.induction_rule -> analogy.copycat)
.venv/bin/python examples/transfer_accounting_demo.py --pair analogy_copycat --device cpu --seeds 2

# content-driven positive (analogy.induction_rule -> analogy.scan @ hd=96)
.venv/bin/python examples/transfer_accounting_demo.py --pair analogy_scan --device cpu --seeds 2
```

Add `--ablate-content` to any of these to also run two unrelated-modality
scaffolds (`memory.delayed_recall`, `quantity.subitizing`) at the same
compute budget. The output then includes a "Content check" block
comparing the related scaffold against each unrelated one, which is the
direct check for the third confound on the page.

Each invocation finishes in under a minute on CPU at the default budget
and prints a verdict line (`positive transfer` / `neutral` /
`negative (scaffold cost)`) for each gap. Pass `--seeds 5 --epochs 4` for
tighter spreads at the cost of a few extra minutes.

## See also

- [Curriculum Engine](engine.md) — how `curriculum.run` orchestrates stages.
- [Consolidation Callbacks](consolidation.md) — runtime mechanisms (replay,
  sleep, freeze) that may yet move the needle when the controls hold.
- [module.mix](mix.md), [`spiral`](engine.md) — curriculum-layer primitives
  for compute-matched comparisons.
