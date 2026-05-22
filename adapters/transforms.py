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


def _normalize_imagenet():
    """ToTensor followed by ImageNet mean/std normalization. 3-channel RGB only."""
    to_float = _to_float_tensor()
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    def convert(value):
        tensor = to_float(value)
        return normalize(tensor)

    return convert


TRANSFORM_REGISTRY = {
    "normalize_0_1": _to_float_tensor,
    "resize_28x28": lambda: transforms.Resize((28, 28)),
    "resize_32x32": lambda: transforms.Resize((32, 32)),
    "normalize_imagenet": _normalize_imagenet,
}


def resolve_transforms(transform_names: list[str]) -> transforms.Compose:
    resolved = []
    for name in transform_names:
        factory = TRANSFORM_REGISTRY.get(name)
        if factory is None:
            raise ValueError(f"Unknown transform '{name}'")
        resolved.append(factory())
    return transforms.Compose(resolved)
