from __future__ import annotations

import torch
from torchvision import transforms


def _to_float_tensor():
    to_tensor = transforms.ToTensor()

    def convert(value):
        if isinstance(value, torch.Tensor):
            value = value.to(torch.float32)
            if value.numel() and value.max() > 1:
                value = value / 255.0
            return value
        return to_tensor(value)

    return convert


TRANSFORM_REGISTRY = {
    "normalize_0_1": _to_float_tensor,
    "resize_28x28": lambda: transforms.Resize((28, 28)),
    "resize_32x32": lambda: transforms.Resize((32, 32)),
    "normalize_imagenet": _to_float_tensor,
}


def resolve_transforms(transform_names: list[str]) -> transforms.Compose:
    resolved = []
    for name in transform_names:
        factory = TRANSFORM_REGISTRY.get(name)
        if factory is None:
            raise ValueError(f"Unknown transform '{name}'")
        resolved.append(factory())
    return transforms.Compose(resolved)
