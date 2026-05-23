# Developmental Harness

The developmental harness branch extends curriculumkit from curriculum
sequencing into a measurement substrate for self-aware intelligence research.
The curriculum-only line remains focused on nodes, adapters, progression,
metrics, callbacks, traces, and SDK tooling. This branch adds the contracts
needed to test whether learning produces durable internal capabilities rather
than only benchmark performance.

The branch still avoids choosing a model architecture. It defines typed
interfaces, state records, execution dispatch, trace events, and validation
discipline that future probes can use once the human supplies Wave A
architecture decisions.

## Developmental Loops

The seven loops are:

- `prediction`: perceive, predict, observe surprise, and update a world model.
- `action`: act, observe, attribute change, and refine policy.
- `memory`: encode, store, retrieve or revise, and consolidate.
- `metacognitive`: estimate competence, decide, act or abstain, and reconcile with outcome.
- `social`: observe another agent, infer belief, adjust, and check against feedback.
- `norm`: act, observe consequence, repair, and generalise.
- `plasticity`: load, route, spawn or consolidate, and measure transfer.

## Node Axes

Developmental nodes use two orthogonal axes:

- `loop`: the developmental pressure applied by the node.
- `knowledge_domain`: the content substrate the node builds or probes.

This avoids collapsing "what is being learned" into "how development is being
pressured." See [Capability Nodes](nodes.md#developmental-nodes) for the full
field list and validation rules.

## Platform Contracts

The Wave 0 substrate is split into narrow contracts:

- [Introspection Contracts](introspection.md) define optional model capabilities
  such as confidence, surprise, memory access, routing, and expert traces.
- [Training State](training-state.md) provides a versioned cross-run sidecar
  for completed stages, metrics, checkpoint paths, and observed capabilities.
- [Execution Types](execution-types.md) reserves dataset, generator,
  environment, and cohort dispatch paths. Environment and cohort remain Wave 0
  stubs.
- [Trace Logging](trace-logging.md) documents developmental trace events for
  checkpoint metrics, curve points, memory access, routing, and expert events.
- [Capability Node Validation](nodes.md#validation) documents the stricter
  `curriculumkit-sdk validate` pass for `category: "developmental"` nodes.

## Wave Plan

Wave 0 is now complete. Wave A is intentionally blocked on human architecture
input.

Copied from `PLANNING/developmental_curriculum_synthesis.md` section 7:

> Folding both docs together, here is the order I would commit to. The waves match the review's lettering so the cross-reference stays clean.
>
> **Wave 0 - Platform substrate (this is the prerequisite for everything else).** ✅
> - Add `category`, `loop`, `loop_step`, `knowledge_domain`, `induced_capability`, `near_train`, `far_transfer`, `expected_curve`, `shortcut_risk`, `regression_probe`, `introspection_required` to the node schema.
> - Add `dataset` / `generator` / `environment` / `cohort` as a node execution type field.
> - Sketch the introspection capability contract (`predict_confidence`, `estimate_surprise`, `read_memory`, `write_memory`, `route_trace`) as Python protocols with no-op defaults.
> - Extend trace logging to support checkpoint-indexed ability curves, surprise curves, memory events, routing summaries.
> - Decide and document: persistent state object across runs (the formal training-state object already on the post-MVP roadmap).
>
> **Wave A - Measurement before expansion (review section 6).**
> - Calibration-vs-action-selection probe.
> - Violation-of-expectation probe (vision, then audio).
> - Source-monitoring probe.
> - Contradiction-revision probe.
> - Routing/depth-trace summary tooling.
>
> These exist to detect whether *any* later curriculum is actually doing something developmental. They're cheap, modality-light, and should land before any of the big node families.
>
> **Wave B - World model + metacognition. Knowledge acquisition begins in parallel here and continues through every later wave.**
> - BabyZWM-style developmental visual diet node (`vision_world` + `physics_intuitive`).
> - Object permanence, containment, contact causality via counterfactual perturbation probes.
> - Self-calibration and abstention nodes that score *action selection*, not verbal confidence.
> - Byte-level language acquisition begins: FineWeb-Edu through a byte tokenizer, perplexity tracked as bits/byte across developmental checkpoints. This runs from Wave B onward - content learning is not a "later phase."
> - Generative math nodes (`math_symbolic`) start as a difficulty-controlled stream.
> - Existing torchvision nodes recategorized under `vision_world` so they sit inside the new schema.
>
> **Wave C - Persistent memory substrate.**
> - Episodic session continuity.
> - Source monitoring.
> - Contradiction revision.
> - Semantic consolidation (with the existing `sleep_phase` callback as the mutation under test).
>
> **Wave D - Social school in simulation.**
> - Joint attention.
> - False belief and second-order belief in scripted worlds.
> - Pedagogy reception (recognize teaching) and production (teach a smaller student, score student delta).
>
> **Wave E - Architecture plasticity.**
> - Routing/depth allocation under domain shift.
> - Expert spawning on novelty.
> - Sleep-then-transfer scored as a *node*, not just a callback side-effect.
>
> **Wave F - Real-world bridge.**
> - Mock email/calendar.
> - Sandboxed browser.
> - Human-reviewed dry runs.
> - Consent-gated live tasks.
>
> Norms (review 4.6) sit across Waves D and F - they need social loops and consequence loops both, and shouldn't be attempted before either.

Implementation note: the final introspection contract includes
`expert_trace` in addition to the five names listed in the synthesis excerpt,
and the contracts raise on missing required capabilities rather than supplying
no-op defaults.
