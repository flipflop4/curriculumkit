# Changelog

## Unreleased

- Removed the broken `auto_advance` parameter from `curriculum.run`. Stage
  progression is now controlled solely by `progression_threshold` and
  `max_epochs`.
- `normalize_imagenet` now applies ImageNet mean/std normalization (previously
  it was an alias for `normalize_0_1`). ImageNet normalization is opt-in; the
  CIFAR-10 node uses `normalize_0_1` to keep values in the declared `[0, 1]`
  input range.
- `MixDataset` index resolution is now O(log N) over the number of source
  datasets via precomputed cumulative offsets.
- Removed a dead `MixNode` branch in `core/scheduler._resolve_stage`.

## 0.1.0-dev

- Initial curriculum engine with PyTorch training loop.
- Canonical MNIST and Fashion-MNIST nodes.
- Torchvision adapters and unified sample API.
- Evaluation runner, callbacks, checkpointing, and `curriculum.mix()`.
- Contributor SDK and generated node registry documentation.
