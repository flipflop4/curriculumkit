# Task 13 — Documentation Content

**Type:** Agent task  
**Prerequisites:** Task 12 complete — CIFAR-10 node exists and is validated.  
**Blocks:** Task 14 (pre-launch requires docs to be complete).

---

## Objective

Write real content for the documentation pages that were scaffolded as stubs in Task 10. The site builds and the structure exists — this task fills in the substance. The result should be a documentation site that a new user can follow to go from zero to a running curriculum in under 30 minutes.

---

## Context

The docs audience is split:
- **New users** — want to understand what curriculumkit is and get something running fast. They will bounce if the getting-started page is vague or requires them to read theory first.
- **Contributors** — want to know exactly how to publish a node or write an adapter. They need precise, mechanical instructions.

Write for both, but prioritise the user path. A contributor who cannot get started will not become a contributor.

The tone throughout: no marketing language, no hedging, no "in the future we plan to." Describe what the software does now.

---

## Deliverables

All files below need real content written. Where a file already has content, review and complete it. Where it is a stub (single line or empty), write it from scratch.

```
docs/
  getting-started.md         # Priority 1 — most important page
  concepts/
    nodes.md                 # What a capability node is
    engine.md                # What the curriculum engine does
    progression.md           # Threshold, max_epochs, weight carry-forward
    callback.md              # The callback interface — including cross-schema example
    mix.md                   # module.mix
    versioning.md            # Node versioning and version pinning
  contributing/
    nodes.md                 # SDK walkthrough for publishing a node
    adapters.md              # How to write a new dataset adapter
    cla.md                   # CLA and licensing (brief)
  nodes/
    index.md                 # Node registry index (auto-generated, review output)
```

Do not rewrite `docs/vision.md` — it is an intentional preservation of the foundation document.

---

## Page Specifications

### `docs/getting-started.md` — Priority 1

Must be end-to-end: from install to a completed training run. No theory. Code first.

Structure:
1. **Install** — `pip install curriculumkit torch torchvision`
2. **Define a model** — provide the `SimpleCNN` from `examples/mnist_to_fashion.py` verbatim. Do not make them write their own model.
3. **Run a two-stage curriculum** — the MNIST → Fashion-MNIST run, with the full `curriculum.run()` call
4. **Understand the output** — annotated example of the training log, explaining each line
5. **Add a callback** — show the `on_stage_complete` callback, explain what it receives and what it should return
6. **Add a mix stage** — add `curriculum.mix(...)` to the stages list, show the output
7. **Next steps** — links to Core Concepts, Node Registry, Contributing

The getting-started page must be self-contained. A reader should be able to complete it with only this page open.

### `docs/concepts/callback.md`

This page has one job beyond explaining the mechanics: address the cross-schema chaining question directly. Include a section "Chaining stages with different input schemas" that explains:
- MNIST/Fashion are `[1, 28, 28]`; CIFAR-10 is `[3, 32, 32]`
- The callback is where you handle model adaptation between stages
- Show a concrete (runnable) example where the callback swaps the first conv layer and resizes

Example to include:

```python
def adapt_for_cifar(model, stage, metrics):
    if stage == "vision.classification.cifar10":
        # Replace the greyscale input conv with an RGB one.
        # The rest of the model is reused with its learned weights.
        model.net[0] = torch.nn.Conv2d(3, 32, kernel_size=3, padding=1)
        torch.nn.init.kaiming_normal_(model.net[0].weight)
    return model
```

Then show the `curriculum.run()` call that uses it across three stages. This is the most interesting real use of the callback and belongs in the docs, not buried in an example file.

### `docs/concepts/versioning.md`

Explain version pinning:
```python
curriculum.run([
    "vision.handwriting.mnist==1.0.0",
    "vision.handwriting.fashion==1.0.0",
], ...)
```

Explain why: reproducibility, experiments that compare curricula, the analogy to `package-lock.json`. Keep it short.

### `docs/contributing/nodes.md`

A complete SDK walkthrough. Mirror what Task 12 actually did:
1. `curriculumkit-sdk new-node --modality vision --id your.node.id --out nodes/.../your.node.json`
2. Edit the generated file — explain each field
3. `curriculumkit-sdk validate`
4. `curriculumkit-sdk check-adapter` — explain what it checks
5. Write a test
6. Run the full test suite
7. Open a PR

This page is the contributor entry point. It must be concrete enough that someone following it produces a valid, merged node.

### `docs/contributing/adapters.md`

Explain when a new adapter is needed (when a dataset is not accessible via torchvision) and how to write one by subclassing `BaseAdapter`. Show the minimal required methods. Point to `adapters/torchvision_adapter.py` as the reference implementation.

---

## Style Rules

- Code blocks are the primary explanation. Prose explains the why.
- All code blocks must be syntactically correct Python (or valid JSON for node specs).
- No emojis, no marketing language ("powerful", "easy", "seamless").
- Link between pages using relative paths (`../concepts/callback.md`), not absolute URLs.
- Every page ends with a "See also" section with 2–3 relevant links.

---

## Acceptance Criteria

- `mkdocs build --strict -f docs/mkdocs.yml` passes with no warnings
- `docs/getting-started.md` contains a complete install-to-running-example sequence with no gaps
- `docs/concepts/callback.md` contains the cross-schema adaptation example
- All code blocks in all pages are syntactically valid Python (spot-check by attempting to parse them)
- No page is a stub (single line or placeholder text)

---

## Do Not

- Invent features that do not exist in the current codebase
- Write `curriculum.run_env()`, DAG traversal, or other post-MVP features as if they exist
- Rewrite `docs/vision.md` — leave it as the foundation document
- Hand-write node registry pages — they are generated by `scripts/generate_node_docs.py`
- Add a changelog entry beyond what already exists — that belongs in a release process
