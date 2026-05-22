# Task 24 — Requirements Gap Sweep

**Status:** Implemented in follow-up to Tasks 19-23.

## Added

- Additional torchvision vision nodes:
  - `vision.classification.imagenette`
  - `vision.classification.flowers102`
  - `vision.classification.food101`
  - `vision.classification.dtd`
  - `vision.classification.eurosat`
  - `vision.classification.oxfordiiitpet`
- Optional modality starter adapters and nodes:
  - `hf.ag_news` / `text.classification.agnews`
  - `hf.imdb` / `text.classification.imdb`
  - `torchaudio.speechcommands_v2` /
    `audio.classification.speechcommands.v2`
  - `gym.cartpole_v1` / `agent.gym.cartpole.v1`
- `resize_160x160` transform for Imagenette's 160px tier.
- Generated docs for the expanded node registry.

## Deliberately Deferred

- `vision.classification.notmnist`: not available in the local
  `torchvision.datasets` version.
- `vision.classification.imagewoof`: not available in the local
  `torchvision.datasets` version.
- Full HF image-dataset support: worthwhile later, but it would add a heavier
  optional image pipeline and needs dataset-name verification.

## Dependency Boundary

The base install still depends only on torch, torchvision, and jsonschema.
Text/audio/agent nodes use optional extras:

```bash
pip install -e ".[text]"
pip install -e ".[audio]"
pip install -e ".[agent]"
```
