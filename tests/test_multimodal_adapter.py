from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import torch
from PIL import Image

from adapters.av_sync_adapter import AudioVideoSyncAdapter
from adapters.multimodal_caption_adapter import MultimodalCaptionAdapter
from adapters.registry import ADAPTER_REGISTRY, get_adapter


ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Test fixtures and stubs
# ---------------------------------------------------------------------------


class _MockTokenizer:
    """Tiny deterministic tokenizer for tests.

    The fallback path in ``MultimodalCaptionAdapter`` only needs an
    ``encode`` method plus an optional ``pad_token_id`` attribute.
    """

    pad_token_id = 0

    def encode(self, text: str) -> list[int]:
        return [ord(ch) % 251 + 1 for ch in text][:64]


class _FakeFlickrDataset:
    """In-memory stand-in for ``datasets.load_dataset(...)`` output.

    Exposes ``__len__`` and ``__getitem__`` returning dicts whose
    ``image`` value is a PIL ``Image.Image``.
    """

    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


def _make_pil_image(seed: int, mode: str = "RGB", size: tuple[int, int] = (32, 32)):
    rng = torch.Generator().manual_seed(seed)
    tensor = torch.randint(0, 255, (size[1], size[0], 3), generator=rng, dtype=torch.uint8)
    if mode == "L":
        tensor = tensor[..., 0]
        return Image.fromarray(tensor.numpy(), mode="L")
    return Image.fromarray(tensor.numpy(), mode="RGB")


@pytest.fixture()
def flickr_node_spec() -> dict:
    with (ROOT / "nodes" / "multimodal" / "caption.flickr30k.v1.json").open(
        "r", encoding="utf-8"
    ) as handle:
        return json.load(handle)


@pytest.fixture()
def ucf101_node_spec() -> dict:
    with (ROOT / "nodes" / "multimodal" / "av_sync.ucf101.v1.json").open(
        "r", encoding="utf-8"
    ) as handle:
        return json.load(handle)


@pytest.fixture()
def patch_load_dataset(monkeypatch):
    """Monkeypatch ``datasets.load_dataset`` to return a fake in-memory set."""

    def _patch(rows: list[dict]):
        fake_dataset = _FakeFlickrDataset(rows)
        # Ensure ``datasets`` is importable as a stub module so the
        # adapter's lazy import succeeds without the real package.
        if "datasets" not in sys.modules:
            stub = types.ModuleType("datasets")
            sys.modules["datasets"] = stub
        else:
            stub = sys.modules["datasets"]

        def fake_load(name: str, split: str = "test", cache_dir=None):
            return fake_dataset

        monkeypatch.setattr(stub, "load_dataset", fake_load, raising=False)
        return fake_dataset

    return _patch


# ---------------------------------------------------------------------------
# MultimodalCaptionAdapter
# ---------------------------------------------------------------------------


def _flickr_rows(count: int) -> list[dict]:
    rows = []
    for i in range(count):
        rows.append(
            {
                "image": _make_pil_image(seed=100 + i, mode="RGB"),
                "caption": [f"a synthetic caption number {i}", "alt"],
                "img_id": str(1000 + i),
            }
        )
    return rows


def test_caption_adapter_registered_in_registry() -> None:
    assert ADAPTER_REGISTRY["hf.flickr30k"] is MultimodalCaptionAdapter


def test_caption_get_adapter_returns_instance(flickr_node_spec: dict) -> None:
    adapter = get_adapter(flickr_node_spec)
    assert isinstance(adapter, MultimodalCaptionAdapter)


def test_caption_sample_has_chw_image_observation(
    flickr_node_spec: dict, patch_load_dataset
) -> None:
    patch_load_dataset(_flickr_rows(20))
    adapter = MultimodalCaptionAdapter(flickr_node_spec)
    adapter._tokenizer = _MockTokenizer()

    sample = adapter.get_sample("train", 0)

    assert isinstance(sample.observation, torch.Tensor)
    assert tuple(sample.observation.shape) == (3, 224, 224)
    assert sample.observation.dtype == torch.float32


def test_caption_sample_target_is_int64_token_tensor(
    flickr_node_spec: dict, patch_load_dataset
) -> None:
    patch_load_dataset(_flickr_rows(20))
    adapter = MultimodalCaptionAdapter(flickr_node_spec)
    adapter._tokenizer = _MockTokenizer()

    sample = adapter.get_sample("train", 0)

    assert isinstance(sample.target, torch.Tensor)
    assert sample.target.dtype == torch.int64
    assert sample.target.ndim == 1


def test_caption_sample_metadata_carries_raw_caption_and_image_id(
    flickr_node_spec: dict, patch_load_dataset
) -> None:
    patch_load_dataset(_flickr_rows(20))
    adapter = MultimodalCaptionAdapter(flickr_node_spec)
    adapter._tokenizer = _MockTokenizer()

    sample = adapter.get_sample("train", 0)

    assert "raw_caption" in sample.metadata
    assert isinstance(sample.metadata["raw_caption"], str)
    assert sample.metadata["raw_caption"]  # non-empty
    assert isinstance(sample.metadata["image_id"], int)
    assert sample.metadata["node_id"] == "multimodal.caption.flickr30k.v1"
    assert sample.metadata["split"] == "train"


def test_caption_dataloader_yields_batches(
    flickr_node_spec: dict, patch_load_dataset
) -> None:
    patch_load_dataset(_flickr_rows(20))
    adapter = MultimodalCaptionAdapter(flickr_node_spec)
    adapter._tokenizer = _MockTokenizer()

    batch = next(iter(adapter.get_dataloader("train", batch_size=4, shuffle=False)))

    assert tuple(batch["observation"].shape) == (4, 3, 224, 224)
    assert batch["target"].dtype == torch.int64
    assert batch["target"].shape[0] == 4


def test_caption_adapter_resolves_string_tokenizer(
    flickr_node_spec: dict, patch_load_dataset, monkeypatch
) -> None:
    """If ``generator.tokenizer`` is a string, the adapter calls
    ``AutoTokenizer.from_pretrained``. We stub the ``transformers``
    module to avoid the real download."""

    patch_load_dataset(_flickr_rows(20))

    captured: dict = {}

    class _StubAutoTokenizer:
        @classmethod
        def from_pretrained(cls, name: str):
            captured["name"] = name
            return _MockTokenizer()

    stub_module = types.ModuleType("transformers")
    stub_module.AutoTokenizer = _StubAutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", stub_module)

    spec = dict(flickr_node_spec)
    spec["generator"] = {"tokenizer": "bert-base-uncased"}
    adapter = MultimodalCaptionAdapter(spec)

    sample = adapter.get_sample("train", 0)

    assert captured["name"] == "bert-base-uncased"
    assert isinstance(sample.target, torch.Tensor)


# ---------------------------------------------------------------------------
# AudioVideoSyncAdapter
# ---------------------------------------------------------------------------


class _FakeUCF101Dataset:
    """Stand-in for ``torchvision.datasets.UCF101``.

    Returns deterministic synthetic video/audio tensors. Each clip's
    audio is filled with the clip index so the test can detect when the
    adapter swaps audio for negative pairs.
    """

    def __init__(self, num_clips: int = 16, frames: int = 4, channels: int = 3,
                 height: int = 16, width: int = 16, audio_len: int = 1024):
        self.num_clips = num_clips
        self.frames = frames
        self.channels = channels
        self.height = height
        self.width = width
        self.audio_len = audio_len

    def __len__(self) -> int:
        return self.num_clips

    def __getitem__(self, index: int):
        video = torch.full(
            (self.frames, self.channels, self.height, self.width),
            fill_value=float(index) / max(self.num_clips, 1),
            dtype=torch.float32,
        )
        # Use a non-constant audio signal per clip so shifts are
        # detectable. The first sample is the clip id, the rest is a
        # ramp; ``torch.roll`` will move both pieces by ``shift``.
        # Ramp uses negative values so the per-clip marker (always a
        # positive number) never collides with any ramp position.
        audio = -torch.arange(self.audio_len, dtype=torch.float32) - 1.0
        audio[0] = float(index + 1) * 1000.0
        info = {"video_path": f"clip_{index}.avi"}
        label = index % 2
        return video, audio, info, label


@pytest.fixture()
def patch_ucf101(monkeypatch):
    """Monkeypatch ``torchvision.datasets.UCF101`` with a synthetic dataset."""

    def _patch(num_clips: int = 16):
        fake = _FakeUCF101Dataset(num_clips=num_clips)

        def fake_ctor(*args, **kwargs):
            return fake

        from torchvision import datasets as tvdatasets

        monkeypatch.setattr(tvdatasets, "UCF101", fake_ctor, raising=False)
        return fake

    return _patch


def test_av_sync_adapter_registered_in_registry() -> None:
    assert ADAPTER_REGISTRY["torchvision.ucf101"] is AudioVideoSyncAdapter


def test_av_sync_sample_returns_two_stream_observation(
    ucf101_node_spec: dict, patch_ucf101
) -> None:
    patch_ucf101(num_clips=32)
    adapter = AudioVideoSyncAdapter(ucf101_node_spec)

    sample = adapter.get_sample("train", 0)

    assert isinstance(sample.observation, dict)
    assert set(sample.observation) == {"video", "audio"}
    assert isinstance(sample.observation["video"], torch.Tensor)
    assert isinstance(sample.observation["audio"], torch.Tensor)


def test_av_sync_target_is_int_label(ucf101_node_spec: dict, patch_ucf101) -> None:
    patch_ucf101(num_clips=32)
    adapter = AudioVideoSyncAdapter(ucf101_node_spec)

    sample = adapter.get_sample("train", 0)

    assert isinstance(sample.target, int)
    assert sample.target in {0, 1}


def test_av_sync_negative_pair_has_non_zero_audio_shift(
    ucf101_node_spec: dict, patch_ucf101
) -> None:
    """At least one of the first several samples must be a negative
    pair whose recorded audio shift is non-zero (the adapter promises
    that mis-aligned audio is rolled by a non-zero offset)."""
    patch_ucf101(num_clips=32)
    adapter = AudioVideoSyncAdapter(ucf101_node_spec)
    dataset = adapter.get_dataset("train")

    saw_negative = False
    for index in range(len(dataset)):
        sample = dataset[index]
        if sample["target"] == 0:
            saw_negative = True
            assert sample["metadata"]["audio_shift"] != 0
    assert saw_negative, "expected at least one negative pair in the fixture"


def test_av_sync_negative_pair_audio_differs_from_self(
    ucf101_node_spec: dict, patch_ucf101
) -> None:
    """A mis-aligned pair must use audio from a different clip — the
    first sample of the audio tensor is the clip id signal, so it must
    not equal the clip's own id signal after shifting."""
    patch_ucf101(num_clips=32)
    adapter = AudioVideoSyncAdapter(ucf101_node_spec)
    dataset = adapter.get_dataset("train")

    for index in range(len(dataset)):
        sample = dataset[index]
        if sample["target"] == 0:
            own_marker = float(index + 1) * 1000.0
            # ``audio`` was rolled, so the marker may no longer be at 0,
            # but it must still be present somewhere in the tensor and
            # must NOT match the own marker.
            assert own_marker not in set(sample["observation"]["audio"].tolist())
            return
    pytest.skip("no negative pair in fixture")


def test_av_sync_dataloader_collates_two_streams(
    ucf101_node_spec: dict, patch_ucf101
) -> None:
    patch_ucf101(num_clips=32)
    adapter = AudioVideoSyncAdapter(ucf101_node_spec)
    loader = adapter.get_dataloader("train", batch_size=4, shuffle=False)

    batch = next(iter(loader))

    assert isinstance(batch["observation"], dict)
    assert batch["observation"]["video"].shape[0] == 4
    assert batch["observation"]["audio"].shape[0] == 4
    assert batch["target"].shape[0] == 4
