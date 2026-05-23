# Capability Nodes

A capability node is a versioned JSON file that tells curriculumkit how to train
and evaluate one learning stage. A node names the dataset adapter, transforms,
input schema, target schema, evaluation metric, threshold, prerequisite nodes,
source URL, and dataset license.

Nodes do not contain raw data. They describe how data should be loaded and what
shape the model should expect.

```json
{
  "id": "vision.handwriting.mnist",
  "version": "1.0.0",
  "modality": "vision",
  "dataset_adapter": "torchvision.mnist",
  "transforms": ["normalize_0_1", "resize_28x28"],
  "input_schema": {
    "shape": [1, 28, 28],
    "dtype": "float32",
    "range": [0, 1]
  },
  "target_schema": {
    "classes": 10
  },
  "task": "classification",
  "evaluation": {
    "metric": "accuracy",
    "threshold": 0.92
  },
  "prerequisites": [],
  "difficulty": 0.15,
  "dataset_license": "CC BY-SA 3.0",
  "dataset_source": "http://yann.lecun.com/exdb/mnist/",
  "requires_competencies": [],
  "grants_competencies": ["vision.digit.classification"],
  "generator": null
}
```

The `id` is the stable name used in `curriculum.run()`. The `version` makes a
node reproducible as its metadata changes. `dataset_adapter` must be registered
in the adapter registry. `input_schema` and `target_schema` define compatibility
with models and mix stages. `evaluation.threshold` controls when the engine can
advance.

When a stage declares `prerequisites`, the engine checks whether those node IDs
appear earlier in the requested run. Missing prerequisites emit a warning by
default. Pass `strict_prerequisites=True` to make that warning a
`CurriculumConfigError`.

Two nodes can be mixed only when their input and target schemas are compatible.
MNIST and Fashion-MNIST both use `[1, 28, 28]` inputs and 10 classes. CIFAR-10
uses `[3, 32, 32]`, so it is a separate stage that needs a model adapted for RGB
input.

## Parameterised transforms

The `transforms` array accepts either bare strings or objects with a `name`
key. Object entries forward their remaining keys to the transform factory:

```json
"transforms": [
  "random_horizontal_flip",
  "random_crop_padded_4",
  {"name": "normalize_mean_std", "mean": [0.5, 0.5, 0.5], "std": [0.2, 0.2, 0.2]}
]
```

See [Transforms reference](transforms.md) for the registered keys and their
parameters.

## Taxonomy

Capability nodes can carry three optional taxonomy fields. They are advisory
metadata for grouping and for future scheduling features; the engine treats
them as a no-op today, and validation succeeds when they are absent.

### Categories

- `perceptual`: builds low-level world representations (vision, audio).
- `motor`: embodied prediction, control, tool use (agent/RL).
- `cognitive`: symbolic abstraction, language, memory, meta-learning.
- `structural`: pressures that shape architecture behaviour (interference,
  compression, novelty, sparse-compute).
- `social`: multi-agent, theory-of-mind, negotiation.
- `self_modification`: architecture search, routing optimisation, memory
  reorganisation.
- `developmental`: harness nodes that make an explicit developmental claim
  about a loop, transfer target, expected curve, and regression probe.

### Phases

A coarse developmental order from the planning doc. Use the integer 1-6:

1. Perceptual foundations - simple vision, simple audio, temporal prediction.
2. Cross-modal alignment - image-text, audio-text, video-audio.
3. Action and agency - RL, navigation, tool use, procedural execution.
4. Symbolic abstraction - logic, arithmetic, language, compositional reasoning.
5. Memory and persistence - delayed recall, episodic tasks, continual learning.
6. Adaptive expansion - novelty injection, expert spawning, consolidation.

### Pressures

For structural-stress nodes, `pressures` is an open list of labels such as
`"interference"`, `"compression"`, `"novelty"`, `"sparse_compute"`. The enum
is intentionally unconstrained so new pressures can be introduced without
schema churn.

The full proposal lives in `PLANNING/curriculum_kit_enhancements.md`.

## Developmental nodes

Developmental node fields are optional. They support the developmental harness
branch and are defined by `PLANNING/developmental_curriculum_synthesis.md`,
which is the canonical reference for their meaning. Existing nodes do not need
to declare these fields.

| Field | Meaning |
|-------|---------|
| `category` | Use `developmental` when the node makes an explicit developmental claim. |
| `loop` | The developmental pressure the node applies. |
| `loop_step` | The step inside that loop, such as `surprise`, `retrieve`, `abstain`, or `repair`. |
| `knowledge_domain` | The content substrate the node builds or probes. |
| `induced_capability` | One-line description of the internal capability the node is meant to construct. |
| `near_train` | Node IDs that should run concurrently or recently to scaffold this node. |
| `far_transfer` | Node IDs expected to improve without direct training if the developmental claim is true. |
| `expected_curve` | The metric, shape, and checkpoint positions expected over development. |
| `shortcut_risk` | The cheap heuristic the model might learn instead of the intended capability. |
| `regression_probe` | Held-out node ID to rerun when checking whether this node caused a regression. |
| `introspection_required` | Optional model capabilities the node needs, such as `estimate_surprise`. |
| `node_execution_type` | Execution path; defaults to `dataset`. |
| `requires_model_factory` | Required and `true` for future `cohort` nodes, because cohort execution needs fresh model instances. |

### Execution types

| Type | Semantics |
|------|-----------|
| `dataset` | Standard adapter-backed train/validation dataloader path. |
| `generator` | Adapter-backed procedural data path using the node's `generator` configuration. |
| `environment` | Future reset/step/close interaction path; Wave 0 stubs raise clearly. |
| `cohort` | Future multi-agent path using a model factory; Wave 0 stubs raise clearly. |

See [Execution Types](execution-types.md) for the dispatch order and current
stub behaviour.

### Validation

`curriculumkit-sdk validate <node>` applies extra discipline to nodes with
`category: "developmental"`. In addition to the JSON schema, developmental
nodes must declare:

- `loop`
- `knowledge_domain`
- `induced_capability`
- `expected_curve.metric`
- `expected_curve.shape`
- `shortcut_risk`
- `regression_probe`
- at least one non-empty transfer set, `near_train` or `far_transfer`

`introspection_required` values must match the published introspection
capability names. A `regression_probe` that does not exist yet is a warning,
not an error, so a node and its probe can be drafted together.

### Developmental loops

| Loop | Pressure |
|------|----------|
| `prediction` | Perceive, predict, observe surprise, and update a world model. |
| `action` | Act, observe, attribute change, and refine policy. |
| `memory` | Encode, store, retrieve or revise, and consolidate. |
| `metacognitive` | Estimate competence, decide, act or abstain, and reconcile with outcome. |
| `social` | Observe another agent, infer belief, adjust, and check against feedback. |
| `norm` | Act, observe consequence, repair, and generalise. |
| `plasticity` | Load, route, spawn or consolidate, and measure transfer. |

### Knowledge domains

| Domain | Content substrate |
|--------|-------------------|
| `lang_bytes` | Byte-level language streams. |
| `math_symbolic` | Arithmetic, algebra, proofs, and symbolic manipulation. |
| `vision_world` | Object recognition, visual scenes, and developmental visual diets. |
| `physics_intuitive` | Contact, containment, occlusion, gravity, and physical dynamics. |
| `code` | Program synthesis, test-driven coding, and software corpora. |
| `audio_world` | Speech, music, environmental sound, and prosody. |
| `procedural` | Instructional sequences such as recipes, how-tos, and task demonstrations. |
| `world_facts` | Encyclopedic and structured factual knowledge. |
| `none` | Pure structural, metacognitive, or cross-domain nodes with no fixed content substrate. |

`expected_curve` records the developmental trajectory a node claims should
appear across checkpoints:

```json
{
  "metric": "surprise_separation_impossible_vs_unusual",
  "shape": "monotonic_rise_then_plateau",
  "checkpoints": [10000, 50000, 200000]
}
```

The schema accepts these fields today. Later SDK validation enforces the full
discipline for nodes that opt into `category: "developmental"`.

## Novelty / OOD

A node can declare `holdout_classes` to mark certain class labels as
out-of-distribution. When the adapter builds the dataset, the listed
labels are filtered out of the **train** split while the **val** split is
left untouched. The configured evaluation metric then measures how the
model generalises to classes it never saw during training.

```json
{
  "id": "structural.novelty.cifar10_holdout.v1",
  "modality": "structural",
  "category": "structural",
  "phase": 6,
  "pressures": ["novelty"],
  "dataset_adapter": "torchvision.cifar10",
  "holdout_classes": [8, 9],
  "evaluation": { "metric": "accuracy", "threshold": 0.5 }
}
```

`holdout_classes` is optional and defaults to no filtering. It is wired
into the torchvision adapter today; other adapters can opt in by calling
`adapters.base.apply_holdout_filter(dataset, node_spec, split)` on their
train source dataset before returning it.

## Cognitive nodes

The `symbolic`, `memory`, and `meta` modalities are served by procedural
adapters in `adapters/synthetic_adapter.py`. They generate data from a
deterministic PRNG so they never need to download anything:

- `cognitive.arithmetic.basic` — small integer `a op b` problems
  (28-class classification because the post-shift target space is
  `[0, 3 * max_value]`).
- `cognitive.logic.boolean` — short boolean formulae over three
  variables; binary classification.
- `memory.nback.v1` — N-back working-memory test with a configurable
  positive-rate prior.
- `memory.delayed_recall.v1` — cue + distractors → recall the cue.
- `meta.fewshot.omniglot.v1` — N-way k-shot episodes built on top of the
  existing Omniglot adapter (downloads only when actually run).

Each accepts a `generator` block on the node JSON for its hyperparameters
(`max_value`, `sequence_length`, `n_way`, etc.).

## Multimodal

`multimodal.caption.flickr30k.v1` and `multimodal.av_sync.ucf101.v1`
demonstrate the multimodal modality. Both ship with full adapters but
need their datasets downloaded — see
[the dataset runbook](../contributing/dataset-runbook.md). The caption
adapter accepts a tokenizer string or instance via
`generator.tokenizer`; the AV-sync adapter emits a `dict` observation
(`{"video": Tensor, "audio": Tensor}`) and therefore requires a
user-supplied `trainer=` callable.

## Tool-use

`tooluse.calculator.v1`, `tooluse.shell.v1`, and `tooluse.http.v1` frame
tool interactions as discrete-action classification:

- Calculator — observation is a tokenised prompt (e.g. `"23 + 4 ="`); target
  is the integer answer (0..99).
- Shell — observation is a tokenised goal; target is one of 20 canned
  shell-command templates. The `tool_use_reward` metric *executes* the
  predicted command in a sandboxed temp dir (`env={"PATH": ""}`,
  allowlisted binaries resolved at import via `shutil.which`,
  `timeout=2`).
- HTTP — observation is a tokenised endpoint request; target is one of 9
  endpoint × parameter templates. A loopback `http.server` is booted on
  an ephemeral port at adapter construction and torn down by
  `cleanup()`.

## See also

- [Curriculum engine](engine.md)
- [Versioning](versioning.md)
- [Publishing a node](../contributing/nodes.md)
- [Consolidation callbacks](consolidation.md)
