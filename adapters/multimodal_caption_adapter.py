"""Adapter for HuggingFace image-caption datasets (default: Flickr30k).

The adapter emits :class:`adapters.base.Sample` instances whose
``observation`` is a ``[3, H, W]`` ``float32`` image tensor and whose
``target`` is a tokenised caption (an ``int64`` 1-D tensor of token ids).
Metadata carries the raw caption text and the upstream image id.

Network access is intentionally lazy and only triggered when
``_build_splits`` runs. Tests monkeypatch ``datasets.load_dataset`` so the
real dataset is never downloaded during the test suite.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torch.utils.data._utils.collate import default_collate

from adapters.base import BaseAdapter, Sample


DEFAULT_TOKENIZER = "bert-base-uncased"


class _MultimodalCaptionDatasetWrapper(Dataset):
    def __init__(
        self,
        adapter: "MultimodalCaptionAdapter",
        dataset,
        split: str,
    ):
        self.adapter = adapter
        self.dataset = dataset
        self.split = split

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict:
        return self.adapter._make_sample(self.dataset[index], self.split, index).as_dict()


class MultimodalCaptionAdapter(BaseAdapter):
    """Wrap a HuggingFace caption dataset (default ``nlphuji/flickr30k``).

    The tokenizer is supplied via ``node_spec["generator"]["tokenizer"]``.
    If the value is a string, the adapter instantiates
    ``transformers.AutoTokenizer.from_pretrained(name)`` on first use; if
    it is an already-instantiated tokenizer (anything with an
    ``encode`` method), the adapter uses it directly. When no tokenizer
    is supplied, the adapter falls back to ``bert-base-uncased``.
    """

    DATASET_KEY_TO_NAME = {
        "hf.flickr30k": "nlphuji/flickr30k",
    }

    def __init__(
        self,
        node_spec: dict,
        data_root: str = "~/.curriculum/data",
        cache_data_root: str | None = None,
        seed: int | None = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        prefetch_factor: int | None = None,
        **kwargs,
    ):
        super().__init__(node_spec, data_root, cache_data_root=cache_data_root)
        self.seed = 42 if seed is None else seed
        self._split_cache: dict[str, Dataset] = {}
        self._tokenizer: Any | None = None
        self._dataloader_kwargs = {
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "persistent_workers": persistent_workers if num_workers > 0 else False,
        }
        if prefetch_factor is not None and num_workers > 0:
            self._dataloader_kwargs["prefetch_factor"] = prefetch_factor

    # ------------------------------------------------------------------
    # BaseAdapter contract
    # ------------------------------------------------------------------

    def get_dataset(self, split: str) -> Dataset:
        self._validate_split(split)
        if split not in self._split_cache:
            self._build_splits()
        return _MultimodalCaptionDatasetWrapper(self, self._split_cache[split], split)

    def get_dataloader(
        self, split: str, batch_size: int = 32, shuffle: bool = True
    ) -> DataLoader:
        if split != "train":
            shuffle = False
        return DataLoader(
            self.get_dataset(split),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=_collate_caption_samples,
            **self._dataloader_kwargs,
        )

    def get_sample(self, split: str, index: int) -> Sample:
        self.get_dataset(split)
        return self._make_sample(self._split_cache[split][index], split, index)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_splits(self) -> None:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "MultimodalCaptionAdapter requires the optional 'datasets' "
                "package. Install with: pip install -e \".[multimodal]\""
            ) from exc

        adapter_key = self.node_spec["dataset_adapter"]
        dataset_name = self.DATASET_KEY_TO_NAME.get(adapter_key, adapter_key)
        cache_dir = self._effective_root

        # ``nlphuji/flickr30k`` ships only a ``test`` split upstream. The
        # adapter splits it into train/val/test internally so the rest of
        # the engine can operate uniformly.
        source = load_dataset(dataset_name, split="test", cache_dir=cache_dir)
        n = len(source)
        train_ratio = float(self.node_spec.get("train_ratio", 0.8))
        val_ratio = float(self.node_spec.get("val_ratio", 0.1))
        if not 0 < train_ratio < 1:
            raise ValueError("train_ratio must be between 0 and 1")
        if not 0 <= val_ratio < 1:
            raise ValueError("val_ratio must be in [0, 1)")
        train_size = int(n * train_ratio)
        val_size = int(n * val_ratio)
        test_size = n - train_size - val_size
        if test_size <= 0:
            test_size = max(1, n - train_size)
            val_size = n - train_size - test_size
        generator = torch.Generator().manual_seed(self.seed)
        train_dataset, val_dataset, test_dataset = random_split(
            source, [train_size, val_size, test_size], generator=generator
        )
        self._split_cache = {
            "train": train_dataset,
            "val": val_dataset,
            "test": test_dataset,
        }

    def _resolve_tokenizer(self) -> Any:
        if self._tokenizer is not None:
            return self._tokenizer

        generator_cfg = self.node_spec.get("generator") or {}
        tokenizer_spec = generator_cfg.get("tokenizer", DEFAULT_TOKENIZER)

        if isinstance(tokenizer_spec, str):
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "MultimodalCaptionAdapter requires the optional "
                    "'transformers' package to load tokenizer "
                    f"'{tokenizer_spec}'. Install with: "
                    "pip install -e \".[multimodal]\""
                ) from exc
            self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_spec)
        else:
            self._tokenizer = tokenizer_spec
        return self._tokenizer

    def _make_sample(self, row: Any, split: str, index: int) -> Sample:
        image_obj, caption_text, image_id = self._unpack_row(row)
        observation = self._coerce_image(image_obj)
        target = self._tokenize(caption_text)
        return Sample(
            observation=observation,
            target=target,
            metadata={
                "node_id": self.node_spec["id"],
                "node_version": self.node_spec["version"],
                "split": split,
                "index": index,
                "raw_caption": str(caption_text),
                "image_id": int(image_id) if image_id is not None else -1,
            },
        )

    @staticmethod
    def _unpack_row(row: Any) -> tuple[Any, str, int | None]:
        """Extract image, caption, and image id from an upstream row.

        ``nlphuji/flickr30k`` rows look like::

            {"image": <PIL.Image>, "caption": [str, str, ...],
             "img_id": "1007129816"}

        Tests can monkeypatch the loader to return synthetic dicts with
        the same shape; we accept either a list of captions or a single
        string for resilience.
        """
        if isinstance(row, dict):
            image_obj = row.get("image")
            caption = row.get("caption")
            if isinstance(caption, (list, tuple)) and caption:
                caption_text = str(caption[0])
            else:
                caption_text = "" if caption is None else str(caption)
            image_id = row.get("img_id") or row.get("image_id") or row.get("id")
            if isinstance(image_id, str):
                try:
                    image_id = int(image_id)
                except ValueError:
                    image_id = abs(hash(image_id)) % (2**31)
            return image_obj, caption_text, image_id
        # Fallback: treat as a tuple ``(image, caption[, image_id])``.
        image_obj = row[0]
        caption_text = str(row[1])
        image_id = row[2] if len(row) > 2 else None
        return image_obj, caption_text, image_id

    def _coerce_image(self, image_obj: Any) -> torch.Tensor:
        expected_shape = tuple(self.node_spec["input_schema"]["shape"])
        if isinstance(image_obj, torch.Tensor):
            tensor = image_obj.to(torch.float32)
        else:
            tensor = self._pil_to_tensor(image_obj, expected_shape)
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        if tensor.shape[0] == 1 and expected_shape[0] == 3:
            tensor = tensor.expand(3, *tensor.shape[1:]).contiguous()
        if tuple(tensor.shape) != expected_shape:
            tensor = self._resize_chw(tensor, expected_shape)
        return tensor.to(torch.float32)

    @staticmethod
    def _pil_to_tensor(image_obj: Any, expected_shape: tuple) -> torch.Tensor:
        target_channels, target_h, target_w = expected_shape
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            Image = None  # type: ignore[assignment]
        if image_obj is None:
            return torch.zeros(expected_shape, dtype=torch.float32)
        if Image is not None and hasattr(image_obj, "convert"):
            mode = "RGB" if target_channels == 3 else "L"
            pil = image_obj.convert(mode).resize((target_w, target_h))
            from torchvision.transforms import functional as TF

            return TF.to_tensor(pil).to(torch.float32)
        # As a last resort, build a tensor from a numpy-like object.
        if hasattr(image_obj, "__array__"):
            import numpy as np

            arr = np.asarray(image_obj, dtype=np.float32)
            if arr.ndim == 2:
                arr = arr[None, :, :]
            elif arr.ndim == 3 and arr.shape[-1] in (1, 3):
                arr = arr.transpose(2, 0, 1)
            tensor = torch.from_numpy(arr).to(torch.float32)
            if tensor.max() > 1.5:
                tensor = tensor / 255.0
            return tensor
        return torch.zeros(expected_shape, dtype=torch.float32)

    @staticmethod
    def _resize_chw(tensor: torch.Tensor, expected_shape: tuple) -> torch.Tensor:
        from torch.nn import functional as F

        target_channels, target_h, target_w = expected_shape
        if tensor.ndim == 3:
            t = tensor.unsqueeze(0)
        else:
            t = tensor
        resized = F.interpolate(
            t, size=(target_h, target_w), mode="bilinear", align_corners=False
        ).squeeze(0)
        if resized.shape[0] != target_channels:
            if resized.shape[0] == 1 and target_channels == 3:
                resized = resized.expand(3, target_h, target_w).contiguous()
            elif resized.shape[0] == 3 and target_channels == 1:
                resized = resized.mean(dim=0, keepdim=True)
        return resized

    def _tokenize(self, caption: str) -> torch.Tensor:
        tokenizer = self._resolve_tokenizer()
        max_length = int(self.node_spec.get("max_caption_length", 32))
        # ``transformers`` tokenizers expose ``__call__`` with padding/
        # truncation kwargs; user-supplied stand-ins only need an
        # ``encode`` method.
        if hasattr(tokenizer, "__call__") and not _is_callable_only_encode(tokenizer):
            try:
                encoded = tokenizer(
                    caption,
                    padding="max_length",
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                ids = encoded["input_ids"][0]
                return ids.to(torch.int64)
            except TypeError:
                pass
        # Fallback to ``.encode`` for minimal/mock tokenizers.
        ids = list(tokenizer.encode(caption))
        ids = ids[:max_length]
        if len(ids) < max_length:
            pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
            ids = ids + [int(pad_id)] * (max_length - len(ids))
        return torch.tensor(ids, dtype=torch.int64)

    @staticmethod
    def _validate_split(split: str) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")


def _is_callable_only_encode(tokenizer: Any) -> bool:
    """Return True for tokenizers that only support ``.encode``.

    Some lightweight mocks define ``__call__`` to do something else
    (e.g. raise). We sniff for the ``return_tensors``/``padding`` kwargs
    that real ``transformers`` tokenizers accept; absence of either means
    we should not call the tokenizer directly.
    """
    call = getattr(tokenizer, "__call__", None)
    if call is None:
        return True
    # ``transformers`` tokenizers have these attributes; mocks usually
    # don't.
    return not hasattr(tokenizer, "pad_token_id") and not hasattr(
        tokenizer, "model_max_length"
    )


def _collate_caption_samples(batch: list[dict]) -> dict:
    """Collate caption samples while keeping ``metadata`` as a list.

    ``Sample.as_dict()`` includes ``next_observation=None`` and a
    metadata dict containing strings, neither of which ``default_collate``
    can stack. We collate ``observation`` and ``target`` tensors, pass
    ``metadata`` through as a list, and preserve ``reward``/``done``
    semantics so downstream code that inspects them keeps working.
    """
    observation = default_collate([sample["observation"] for sample in batch])
    target = default_collate([sample["target"] for sample in batch])
    metadata = [sample["metadata"] for sample in batch]
    return {
        "observation": observation,
        "target": target,
        "metadata": metadata,
        "reward": default_collate([sample.get("reward", 0.0) for sample in batch]),
        "done": default_collate([sample.get("done", False) for sample in batch]),
        "next_observation": None,
    }
