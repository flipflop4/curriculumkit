from __future__ import annotations

import inspect
from typing import Any, Callable, Mapping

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


def _normalize_cifar10():
    to_float = _to_float_tensor()
    normalize = transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616],
    )

    def convert(value):
        return normalize(to_float(value))

    return convert


def _normalize_cifar100():
    to_float = _to_float_tensor()
    normalize = transforms.Normalize(
        mean=[0.5071, 0.4865, 0.4409],
        std=[0.2673, 0.2564, 0.2762],
    )

    def convert(value):
        return normalize(to_float(value))

    return convert


def _normalize_mean_std(mean: list[float], std: list[float]):
    """ToTensor followed by Normalize with caller-supplied mean and std."""
    to_float = _to_float_tensor()
    normalize = transforms.Normalize(mean=list(mean), std=list(std))

    def convert(value):
        return normalize(to_float(value))

    return convert


TRANSFORM_REGISTRY: dict[str, Callable[..., Any]] = {
    "normalize_0_1": _to_float_tensor,
    "normalize_imagenet": _normalize_imagenet,
    "normalize_cifar10": _normalize_cifar10,
    "normalize_cifar100": _normalize_cifar100,
    "normalize_mean_std": _normalize_mean_std,
    "resize_28x28": lambda: transforms.Resize((28, 28)),
    "resize_32x32": lambda: transforms.Resize((32, 32)),
    "resize_64x64": lambda: transforms.Resize((64, 64)),
    "resize_96x96": lambda: transforms.Resize((96, 96)),
    "resize_160x160": lambda: transforms.Resize((160, 160)),
    "resize_224x224": lambda: transforms.Resize((224, 224)),
    "center_crop_28x28": lambda: transforms.CenterCrop((28, 28)),
    "center_crop_32x32": lambda: transforms.CenterCrop((32, 32)),
    "random_horizontal_flip": lambda p=0.5: transforms.RandomHorizontalFlip(p=p),
    "random_crop_padded_4": lambda: transforms.RandomCrop(
        32, padding=4, padding_mode="reflect"
    ),
    "random_rotation_15": lambda: transforms.RandomRotation(15),
    "color_jitter_mild": lambda: transforms.ColorJitter(
        brightness=0.2, contrast=0.2, saturation=0.2
    ),
    "to_grayscale_1ch": lambda: transforms.Grayscale(num_output_channels=1),
    "to_grayscale_3ch": lambda: transforms.Grayscale(num_output_channels=3),
}


def _build_transform(name: str, kwargs: Mapping[str, Any]) -> Any:
    factory = TRANSFORM_REGISTRY.get(name)
    if factory is None:
        raise ValueError(f"Unknown transform '{name}'")
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        signature = None
    if signature is not None:
        accepted = {
            param.name
            for param in signature.parameters.values()
            if param.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        }
        accepts_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in signature.parameters.values()
        )
        if not accepts_var_kw:
            unknown = set(kwargs) - accepted
            if unknown:
                raise ValueError(
                    f"Unknown kwargs for transform '{name}': "
                    f"{sorted(unknown)}; accepted: {sorted(accepted)}"
                )
    try:
        return factory(**kwargs)
    except TypeError as exc:
        raise ValueError(
            f"Invalid kwargs for transform '{name}': {exc}"
        ) from exc


def resolve_transforms(transform_specs: list[Any]) -> transforms.Compose:
    """Resolve a list of transform specs into a torchvision Compose.

    Each spec is either a string (registry key) or a dict with a required
    ``name`` key and any additional kwargs forwarded to the factory.
    """
    resolved = []
    for spec in transform_specs:
        if isinstance(spec, str):
            resolved.append(_build_transform(spec, {}))
            continue
        if isinstance(spec, Mapping):
            if "name" not in spec:
                raise ValueError(
                    "Object-form transform spec is missing required 'name' key"
                )
            name = spec["name"]
            if not isinstance(name, str):
                raise ValueError(
                    f"Transform 'name' must be a string, got {type(name).__name__}"
                )
            kwargs = {key: value for key, value in spec.items() if key != "name"}
            resolved.append(_build_transform(name, kwargs))
            continue
        raise ValueError(
            f"Transform spec must be a string or object, got {type(spec).__name__}"
        )
    return transforms.Compose(resolved)
