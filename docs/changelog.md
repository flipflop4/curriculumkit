# Changelog

## Unreleased

## developmental-harness — wave-0

- ADR 001: Added two-axis developmental node organization with `loop` and
  `knowledge_domain`.
- ADR 002: Added model introspection contracts for confidence, surprise,
  memory, routing, and expert traces.
- ADR 003: Added versioned persistent `TrainingState` for cross-run state.
- ADR 004: Added support for model supplier callables in `curriculumkit.run()`.
- ADR 005: Added `node_execution_type` dispatch with environment and cohort
  stubs.
- ADR 006: Added append-only developmental trace events for curves, memory,
  routing, and expert lifecycle evidence.

- Added engine lifecycle controls for `save_checkpoints`, `checkpoint_dir`,
  `cleanup_datasets`, `cache_data_root`, `on_epoch_end`, and
  `on_run_complete`.
- Added engine ergonomics for `device`, `seed`, dataloader worker knobs,
  configurable default optimizer/loss/scheduler, early stopping, per-stage
  progression thresholds, and `last_run_id`.
- Added structured JSONL run traces, `resume_from`, `curriculum.list_runs()`,
  and `curriculumkit-sdk list-runs`.
- Added weighted `curriculum.mix(..., weights=...)`, configurable mixed
  thresholds, and prerequisite warnings with `strict_prerequisites=True`.
- Expanded `curriculumkit-sdk` with `list-nodes`, `doctor`, `run`, and
  additional `new-node` flags.
- Added `curriculumkit-sdk config` plus `--data-root` and `--cache-data-root`
  support for SDK runs.
- Added additional torchvision-backed natural-image nodes: Imagenette,
  Flowers102, Food101, DTD, EuroSAT, and Oxford-IIIT Pet.
- Added optional starter adapters and nodes for Hugging Face text datasets,
  torchaudio SpeechCommands, and Gymnasium CartPole.
- Added 10 torchvision-backed vision nodes: KMNIST, QMNIST, USPS,
  EMNIST-letters, SEMEION (MNIST-shape siblings); SVHN (natural digits);
  CIFAR-100, STL10, GTSRB (harder natural image classification); and
  Omniglot (one-shot character recognition).
- `TorchvisionAdapter._build_source_dataset` now dispatches on
  `dataset_adapter` to handle datasets whose torchvision constructor differs
  from MNIST-style (SVHN, EMNIST, STL10, Omniglot, GTSRB, SEMEION).
- Expanded the metric registry with `top_k_accuracy`, `f1_macro`, `f1_micro`,
  `precision_macro`, `recall_macro`, `mse`, `mae`, `auroc`, and `iou`.
- Nodes may now pass parameters to metrics via `evaluation.metric_kwargs`
  (e.g. `{"k": 5}` for `top_k_accuracy`).
- The evaluator no longer argmaxes predictions when the metric is a
  regression metric (`mse`, `mae`); raw float outputs pass through.
- New documentation page: `concepts/metrics.md` listing every registered
  metric and documenting `register_metric` for user-defined metrics.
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
