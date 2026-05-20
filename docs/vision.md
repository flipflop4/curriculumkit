# AI Curriculum Platform — Foundation Plan

---

## Start With the Experience

Before architecture, before schemas, before infrastructure — this is what the platform exists to enable:

```python
import curriculum

def my_callback(model, stage, metrics):
    if stage == "vision.handwriting.fashion":
        model.add_expert_head()
        model.prune(threshold=0.01)
    return model

curriculum.run(
    [
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
        "vision.classification.cifar10",
        curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion")
    ],
    model=my_model,
    train_ratio=0.8,
    progression_threshold=0.92,
    max_epochs=50,
    auto_advance=True,
    on_stage_complete=my_callback   # optional
)
```

That single call:

- Fetches and normalizes each dataset automatically
- Trains until threshold is met, or max_epochs is reached
- Evaluates on the holdout split
- Advances to the next stage without manual intervention
- Carries weights forward between stages by default
- Hands control back to the user at each stage boundary via callback
- Finishes with a mixed interleaving stage across two prior modules

This is what the platform is. Everything else is infrastructure that makes it possible.

---

## Core Thesis

Modern AI education infrastructure is fragmented:

- datasets live in one place
- model architectures in another
- benchmark suites somewhere else
- training scripts scattered across repositories
- framework-specific examples that don't transfer

What is missing is a **curriculum layer** — a standard way to define, compose, and traverse learning progressions that is independent of any specific model, framework, or hardware.

The platform should not dictate:

- model architecture
- training strategy
- framework
- hardware
- optimizer
- inference runtime

It should define:

- learning units
- competency graphs
- modality schemas
- task interfaces
- evaluation contracts
- curriculum progression

The system is a **curriculum engine with standardized learning interfaces** — not a training framework.

This separation is the foundation. Getting it right means the ecosystem can evolve independently of model trends.

---

## Design Principles

**Lead with the contributor experience.**
The platform succeeds if contributors can publish a module in under an hour and users can install it in one line.

**Own the manifest, not the data.**
The platform does not need to host terabytes of raw datasets. It needs to know how to obtain, normalize, and expose them. This is the difference between npm and a file server.

**Curriculum is not a playlist.**
A linear sequence of modules is a beginner-friendly UI. The underlying structure is a DAG — skills branch, merge, and transfer. The engine should support both.

**Synthetic generation is first-class.**
Static datasets are finite and memorizable. A node that can generate infinite curriculum samples at configurable difficulty is more valuable than one tied to a fixed corpus.

**Evaluation should measure transfer, not just accuracy.**
Leaderboard-centric design distorts incentives. The platform should track how well competencies generalize, how efficiently a model traverses a curriculum, and how robustly skills are retained — not just whether a threshold was hit.

**The platform standardizes curriculum interfaces, not model internals.**
People will inevitably ask for optimizer standards, checkpoint formats, activation APIs, pruning APIs, memory APIs, and distributed training APIs. The answer is always the same: that is not this platform's boundary. Holding this line early prevents scope creep that would collapse the project into another framework.

**Curricula must fail deterministically and resumably.**
When a node cannot converge, a transform fails, a dataset disappears, a callback corrupts the model, or a metric oscillates indefinitely — the platform must fail with a clear error and leave enough state that the run can be resumed from the last successful stage. Silent failure or unrecoverable corruption is unacceptable.

**Do not attempt AGI ontology design.**
The first objective is to make curricula composable. Overdesign at the schema layer would kill the project before it begins.

---

## Core Abstraction — The Capability Node

Everything in the platform is a Capability Node.

```json
{
  "id": "vision.handwriting.mnist",
  "version": "1.0.0",
  "modality": "vision",
  "dataset_adapter": "torchvision.mnist",
  "transforms": [
    "normalize_0_1",
    "resize_28x28"
  ],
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
  "difficulty": 0.15
}
```

Notice: no raw image blobs, no hosted data, no storage burden. The adapter layer handles acquisition. The node defines everything else.

### Node Versioning

Nodes must be versioned from day one. Without it, evaluations become non-reproducible, transforms drift silently, and community benchmarks change under active experiments.

Curriculum runs should pin node versions:

```python
curriculum.run([
    "vision.handwriting.mnist==1.0.0",
    "vision.handwriting.fashion==1.2.1"
], ...)
```

This is analogous to `package-lock.json`, Docker image digests, or dataset fingerprints. It is not optional infrastructure — it is what makes the platform trustworthy as a research tool. Ship it in v1.

A node exposes a unified sample interface:

```json
{
  "observation": { ... },
  "target": { ... },
  "metadata": { ... }
}
```

And optionally, for reinforcement and sequential settings:

```json
{
  "reward": 0.0,
  "done": false,
  "next_observation": { ... }
}
```

This single interface supports supervised learning, self-supervised learning, reinforcement learning, imitation learning, and curriculum scheduling — all under one abstraction.

---

## Curriculum Structure — The DAG

The curriculum is a directed acyclic graph, not a linear course.

```
vision.handwriting.mnist
    ├─ vision.handwriting.fashion
    │   ├─ vision.classification.cifar10
    │   └─ vision.segmentation.basic
    └─ vision.texture.analysis
```

Skills branch and merge. Transfer pathways exist. Different architectures may traverse the graph differently. The engine supports:

- multiple valid paths through the graph
- adaptive progression based on competency signals
- skipping stages where mastery is already demonstrated
- architecture-specific specialization at the node level

### module.mix

A first-class primitive for interleaving stages:

```python
curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion")
```

This creates a synthetic node that samples from multiple sources simultaneously. Interleaved practice improves retention and generalization. It is a legitimate curriculum technique — not a workaround.

---

## Progression Engine

### Threshold and Escape

```python
progression_threshold=0.92,  # advance when holdout score reaches this
max_epochs=50                 # advance regardless after this many epochs
```

If a model plateaus and never reaches threshold, `max_epochs` prevents indefinite stalling. Both parameters are required. There is no magic progression logic.

### Weight Carry-Forward

By default, weights carry forward between stages. This is curriculum learning in the classical sense — earlier stages scaffold later ones.

### Training State and the Callback

By default, the platform carries model weights forward between stages. In v1, that is all it carries.

But the callback signature is designed to accommodate more:

```python
def my_callback(model, stage, metrics):
    # Do anything here:
    # - Add an expert head
    # - Prune dead weights
    # - Run a replay buffer
    # - Freeze layers
    # - Log to your own system
    return model  # return the (optionally modified) model
```

The callback receives:

- the model at the end of the completed stage
- the stage identifier
- the full metrics dict from evaluation

It returns the model — optionally modified — which the engine carries into the next stage.

The platform does not care what happens inside the callback. This is intentional. It keeps the engine honest about what it owns and what it doesn't.

**Note on future state:** Curricula beyond supervised vision tasks will eventually need to carry more than weights — optimizers, replay buffers, memory systems, retrieval caches. The platform acknowledges this. The callback boundary is where that additional state lives for now, managed by the user. A formal training state object is post-MVP scope.

---

## What the Platform Owns

### The Schema Layer (stable)

Defines modalities, tensor formats, metadata contracts, and task contracts. This layer must remain stable. Breaking changes here break every node in the ecosystem.

### The Capability Graph (evolving)

Defines prerequisite structure, competency relationships, and transfer pathways. This evolves continuously as contributors add nodes.

### Curriculum Metadata (small, critical)

- dependency graphs
- competency scores
- schemas and transforms
- task specs
- evaluation contracts

This is the real intellectual core. It is also cheap to host.

### Synthetic Generators (strategically important)

```python
generator(task_difficulty=0.3, seed=42) -> sample
```

Every node should optionally support a generator. Synthetic curricula scale infinitely. Adaptive difficulty becomes possible. Benchmarking becomes reproducible. Models cannot memorize finite corpora.

### Tiny Canonical Datasets (cheap, valuable)

Small datasets for core lessons: edge detection, XOR, toy language parsing, symbolic reasoning, simple RL environments. These are owned and hosted directly by the platform.

### Runtime Adapters (thin wrappers)

Adapters for PyTorch, TensorFlow, JAX, RLlib, and custom runtimes. These should be as thin as possible.

---

## What the Platform Does Not Own

Raw dataset files for large open datasets. The platform provides adapters that fetch, normalize, and expose them — but does not mirror them.

```json
{
  "dataset_adapter": "torchvision.mnist",
  "transforms": ["normalize_0_1", "resize_28x28"]
}
```

The user installs the curriculum node. The adapter pulls the dataset from its canonical source. The platform standardizes shape, targets, and interfaces. Curriculum begins.

This avoids copyright issues, redistribution restrictions, storage costs, and bandwidth bills. The platform's role is **curriculum orchestrator**, not dataset warehouse.

---

## Initial Modalities

Version 1 supports a minimal set. Resist the urge to expand prematurely.

**Vision** — images, segmentation masks, bounding boxes. Core primitives: edges, shapes, textures, classification, localization.

**Text** — token streams, structured text, sequence pairs. Core primitives: tokenization, syntax, embeddings, semantic similarity, retrieval, reasoning.

**Audio** — waveforms, spectrograms, event streams. Core primitives: phonemes, speaker separation, transcription, semantic parsing.

**Agent / Tool Use** — JSON state, tool definitions, environment observations. Core primitives: planning, action selection, memory, reflection, tool routing.

Agent / Tool Use is the hardest modality to standardize and the most strategically important. JSON state and tool definitions are far less uniform than image tensors. This deserves dedicated design attention, not a footnote.

---

## Capability Contracts

Schemas are structural. Capability contracts are semantic.

A node should eventually declare not just what data it expects, but what competencies it requires and what it grants:

```json
{
  "requires_competencies": ["vision.edges.basic"],
  "grants_competencies": ["vision.handwriting.recognition"]
}
```

This is what eventually enables automated curriculum construction, transfer analysis, adaptive traversal, and architecture-aware routing. Without it, the capability graph remains mostly manual — contributors have to wire prerequisites by hand and there is no way to reason about what a model can do after a given stage.

In v1, this can be as simple as a free-text `provides` and `requires` field on each node. The semantics don't need to be machine-readable on day one. The habit of declaring them does.

---



Contributors should be able to publish:

- datasets and dataset adapters
- synthetic generators
- evaluation protocols
- curriculum nodes
- prerequisite graphs
- environment definitions

Installation should feel like a package manager:

```bash
ai-curriculum install vision.basic_edges
ai-curriculum install language.semantic_similarity
```

The barrier to contribution must be extremely low. Wikipedia succeeded before completeness. PyPI succeeded before package quality. The goal is a minimum viable educational substrate, not a curated museum.

---

## Evaluation Philosophy

The platform **records** transfer characteristics rather than scoring them. Transfer is not a single number — it can be positive or negative, it may depend on architecture, and it may only emerge after subsequent stages. The platform's job is to model transfer, not grade it.

What the platform records:

- transfer characteristics across domains (direction, magnitude, latency)
- generalization beyond training distribution
- robustness to distribution shift
- sample efficiency — how much data was needed to reach competency
- curriculum traversal efficiency — did earlier stages scaffold later ones
- retention — does performance on stage N degrade after training on stage N+1

Not just benchmark accuracy.

Competency graphs risk a different failure than leaderboards: so much structure that nobody knows what to optimize for. The platform needs enough convergence points that contributors can tell whether a module is good. This remains an open design problem for v1.

---

## Minimum Viable Product

The MVP is deliberately small. The goal is one end-to-end working experience, not a complete platform.

**Target:** A user trains a model through a two-stage progressive curriculum — MNIST then Fashion-MNIST — with automatic threshold-based advancement and optional callback, without writing any dataset loading or eval loop code.

**MVP components:**

1. **Capability node spec** — simple JSON schema for vision.handwriting.mnist and vision.handwriting.fashion
2. **Dataset adapters** — torchvision wrappers for MNIST, Fashion-MNIST, CIFAR-10
3. **Unified sample API** — single observation/target format across all adapters
4. **Progression engine** — threshold check, max_epochs escape, weight carry-forward
5. **Callback interface** — on_stage_complete hook with model, stage, metrics
6. **Evaluation runner** — architecture-agnostic accuracy scoring on holdout split
7. **module.mix primitive** — basic interleaving of two nodes
8. **Contributor SDK** — enough to publish a new node and adapter

Everything else — the full DAG engine, adaptive scheduling, synthetic generators, the community ecosystem — comes after the MVP works end to end.

---

---

## Post-MVP Roadmap

These are not MVP scope. They are documented here so architectural decisions made in v1 do not accidentally foreclose them.

---

### Formal Training State Object

The callback currently lets users manage optimizer state, replay buffers, and memory systems themselves. Once agent and RL modalities mature, the platform will need a first-class state object:

```python
state = {
    "model": ...,
    "optimizer": ...,
    "memory": ...,
    "replay_buffer": ...,
    "metadata": ...
}
```

The callback signature should eventually accept and return this full state rather than just the model. Design the callback boundary now with this in mind — do not make model the only passable object.

---

### Node vs. Environment

Static tasks (MNIST classification) and persistent environments (web navigation, robotics, tool use, multi-agent planning) are genuinely different abstractions. The current node spec works for sampled IID observations. It becomes awkward for environments with persistent state.

Eventually the platform will need:

```python
curriculum.run_env("agent.browser.dom.v1", ...)
```

as a parallel entry point to `curriculum.run`. Do not collapse these in v1, but do not design the node spec in a way that makes environments impossible to add later.

---

### Curriculum Trace Logging

Every run should eventually emit a structured learning trace:

```json
{
  "stage": "vision.handwriting.mnist",
  "epochs_to_mastery": 12,
  "transfer_gain": 0.18,
  "catastrophic_forgetting": 0.03
}
```

This data is potentially more valuable than the curricula themselves. It enables architecture comparison, curriculum optimization, and meta-learning research. It is the basis for eventually asking: given this architecture and this task, what is the optimal curriculum? Build the logging hooks in v1 even if the analysis tooling comes later.

---

### Competency Profiles

Right now progression is scalar — accuracy threshold, advance or not. Intelligence is multidimensional. A future node should be able to expose:

```json
{
  "competencies": {
    "shape_recognition": 0.82,
    "noise_robustness": 0.44,
    "sample_efficiency": 0.91
  }
}
```

This is one of the strongest long-term differentiators from benchmark suites and flat evaluation systems. A model that scores 0.92 overall but 0.44 on noise robustness tells a very different story than the aggregate number alone. Don't design the evaluation contract in a way that makes multidimensional competency impossible to add — reserve the field.

---

### Curriculum as a Publishable Artifact

Right now modules are the unit of sharing. Eventually a full curriculum run — the node sequence, pinned versions, thresholds, mix nodes, callback descriptions — should itself be shareable and reproducible as a single file, something like:

```yaml
# curriculum.lock.yaml
nodes:
  - id: vision.handwriting.mnist
    version: 1.0.0
  - id: vision.handwriting.fashion
    version: 1.2.1
progression_threshold: 0.92
max_epochs: 50
mix:
  - [vision.handwriting.mnist, vision.handwriting.fashion]
```

This is when the platform starts to look like git for training regimes — someone publishes a curriculum that produced a strong result, others can reproduce and build on it exactly. Design the run configuration to be serializable from the start.

---



The platform is **educational infrastructure for machine intelligence**.

Not another ML framework. Not another dataset repository. Not another benchmark site. Not another training toolkit.

The long-term possibility, if the substrate is right:

- architecture-independent competency tracking
- transferable machine learning curricula
- interoperable cognitive benchmarks
- machine capability graphs that evolve with the field

The closest analogies: language server protocol (a thin, stable contract that unlocked an ecosystem without trying to be the ecosystem), npm (own the manifest layer, not the files), git (succeed before the ecosystem is mature).

Not SCORM — which achieved adoption but became infamous for rigidity and lowest-common-denominator design.

The distinction that matters most in v1: keep the schema layer conservative, ship the contributor experience early, and let the ecosystem fill the gaps.
