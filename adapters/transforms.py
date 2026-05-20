from __future__ import annotations

from torchvision import transforms


TRANSFORM_REGISTRY = {
    "normalize_0_1": transforms.ToTensor,
    "resize_28x28": lambda: transforms.Resize((28, 28)),
    "resize_32x32": lambda: transforms.Resize((32, 32)),
    "normalize_imagenet": lambda: transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
}


def resolve_transforms(transform_names: list[str]) -> transforms.Compose:
    resolved = []
    for name in transform_names:
        factory = TRANSFORM_REGISTRY.get(name)
        if factory is None:
            raise ValueError(f"Unknown transform '{name}'")
        resolved.append(factory())
    return transforms.Compose(resolved)
