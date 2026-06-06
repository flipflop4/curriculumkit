# Contributing

## Overview

All contributions require the [Contributor License Agreement](CLA.md). The CLA bot will check pull requests and confirm whether the contributor has signed.

Curriculumkit welcomes focused contributions to capability nodes, adapters, documentation, and tests.

## CLA

Please read and sign the [CLA](CLA.md) before opening a pull request. The CLA is a licence grant, not a copyright transfer.

## License

Curriculumkit is licensed under the Apache License 2.0. Capability nodes may
reference third-party datasets, but those datasets remain under their original
licenses and terms. Include `dataset_source` and `dataset_license` in node specs
so users can review upstream requirements before downloading data.

When you open your first PR, a bot will ask you to sign the CLA. Click the link in the bot comment and sign via GitHub OAuth.

## How to Publish a Node

1. Run `curriculumkit-sdk new-node --modality vision --id vision.your.node --out nodes/vision/your.node.json`.
2. Edit the generated file so it describes the capability, inputs, targets, evaluation, prerequisites, dataset source, and version.
3. Run `curriculumkit-sdk validate nodes/vision/your.node.json`.
4. Write an adapter in `adapters/` when the node needs a new data source.
5. Run `curriculumkit-sdk check-adapter nodes/vision/your.node.json`.
6. Run `python -m pytest tests/`.
7. Open a pull request.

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

## Running the Docs Locally

```bash
pip install mkdocs-material
pip install -e ".[dev]"
python scripts/generate_node_docs.py
mkdocs build -f docs/mkdocs.yml
mkdocs serve -f docs/mkdocs.yml
```

## Submitting a PR

Use the pull request template, describe the behavioural change, confirm tests pass, confirm node schema validation where relevant, and make sure the CLA check is green.
