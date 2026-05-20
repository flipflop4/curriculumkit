# Contributing

## Overview

All contributions require the [Contributor License Agreement](CLA.md). The CLA bot will check pull requests and confirm whether the contributor has signed.

Curriculumkit welcomes focused contributions to capability nodes, adapters, documentation, and tests.

## CLA

Please read and sign the [CLA](CLA.md) before opening a pull request. The CLA is a licence grant, not a copyright transfer.

## How to Publish a Node

Add node metadata under `nodes/` and validate it against `nodes/schema.json`. Node content should describe capability, inputs, targets, evaluation, prerequisites, and versioning.

## How to Write an Adapter

Adapters should stay thin. They acquire source data, normalize it into the node contract, and avoid owning model architecture or training policy.

## Code Style

Keep changes small, explicit, and aligned with the existing project structure. Use clear names and avoid framework-specific assumptions outside adapter boundaries.

Callbacks passed as `on_stage_complete` must accept `(model, stage, metrics)` and return either the model to carry forward or a dict containing a `"model"` key. The metrics dict includes `primary_metric`, `primary_score`, `threshold`, `threshold_met`, `competencies`, `num_samples`, and `evaluation_seconds`.

## Running Tests

Run the project test suite before submitting a pull request:

```bash
python -m pytest
```

## Submitting a PR

Use the pull request template, describe the behavioral change, confirm tests pass, confirm node schema validation where relevant, and make sure the CLA check is green.
