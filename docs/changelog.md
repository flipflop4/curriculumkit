# Changelog

## Unreleased

- Expanded the transforms registry with augmentations
  (`random_horizontal_flip`, `random_crop_padded_4`, `random_rotation_15`,
  `color_jitter_mild`, `to_grayscale_1ch`, `to_grayscale_3ch`), additional
  resize and center-crop keys (`resize_64x64`, `resize_96x96`,
  `resize_224x224`, `center_crop_28x28`, `center_crop_32x32`), and
  normalization keys (`normalize_cifar10`, `normalize_cifar100`,
  `normalize_mean_std`).
- `transforms` entries in node JSON may now be objects of the form
  `{"name": ..., ...kwargs}` as well as bare strings. String entries continue
  to validate and resolve identically.
- New documentation page: `concepts/transforms.md` listing every registered
  transform key and its parameters.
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
