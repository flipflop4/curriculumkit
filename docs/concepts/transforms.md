# Transforms

Transforms are preprocessing and augmentation steps applied to each sample
before it reaches the model. Nodes declare them under `transforms`, and the
adapter resolves them into a single `torchvision.transforms.Compose` via
`adapters.transforms.resolve_transforms()`.

A `transforms` entry is either a string (registry key) or an object with a
required `name` key and any factory keyword arguments:

```json
"transforms": [
  "random_horizontal_flip",
  "random_crop_padded_4",
  {"name": "normalize_mean_std", "mean": [0.5, 0.5, 0.5], "std": [0.2, 0.2, 0.2]}
]
```

Unknown names raise `ValueError`. Unknown keyword arguments raise `ValueError`
with a list of the kwargs the factory accepts.

## Registered transforms

### Conversion and normalization

| Key | What it does | Parameters |
|-----|--------------|------------|
| `normalize_0_1` | Converts the sample to a `float32` tensor in `[0, 1]`. Scales by `1/255` if the input came in as a byte tensor or PIL image. | — |
| `normalize_imagenet` | `normalize_0_1` followed by ImageNet mean/std normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). 3-channel RGB only. | — |
| `normalize_cifar10` | `normalize_0_1` followed by CIFAR-10 mean/std normalization (`mean=[0.4914, 0.4822, 0.4465]`, `std=[0.2470, 0.2435, 0.2616]`). | — |
| `normalize_cifar100` | `normalize_0_1` followed by CIFAR-100 mean/std normalization (`mean=[0.5071, 0.4865, 0.4409]`, `std=[0.2673, 0.2564, 0.2762]`). | — |
| `normalize_mean_std` | `normalize_0_1` followed by `Normalize` with caller-supplied statistics. | `mean: list[float]`, `std: list[float]` (both required) |

### Resize and crop

| Key | What it does | Parameters |
|-----|--------------|------------|
| `resize_28x28` | Resize to 28×28. | — |
| `resize_32x32` | Resize to 32×32. | — |
| `resize_64x64` | Resize to 64×64. | — |
| `resize_96x96` | Resize to 96×96. | — |
| `resize_160x160` | Resize to 160×160. | — |
| `resize_224x224` | Resize to 224×224 (ImageNet-style models). | — |
| `center_crop_28x28` | Center-crop to 28×28. | — |
| `center_crop_32x32` | Center-crop to 32×32. | — |

### Augmentation

| Key | What it does | Parameters |
|-----|--------------|------------|
| `random_horizontal_flip` | Flip horizontally with probability `p`. | `p: float` (default `0.5`) |
| `random_crop_padded_4` | The canonical CIFAR augmentation: pad by 4 pixels (reflection) and take a random 32×32 crop. | — |
| `random_rotation_15` | Random rotation in the range ±15°. | — |
| `color_jitter_mild` | `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)`. | — |
| `to_grayscale_1ch` | Convert to single-channel grayscale. | — |
| `to_grayscale_3ch` | Convert to 3-channel grayscale (replicates the luminance channel). | — |

## Adding a transform

Register a new factory in `adapters/transforms.py`. The factory may take
keyword arguments to support parameterised use. See
[Writing an adapter](../contributing/adapters.md#adding-a-transform) for the
full contributor walkthrough.

## See also

- [Capability nodes](nodes.md)
- [Writing an adapter](../contributing/adapters.md)
