"""Adapter for audio-video synchronisation tasks built on UCF101.

Wraps :class:`torchvision.datasets.UCF101` and emits paired
``(video, audio)`` observations alongside a binary ``aligned`` label.
Positive (aligned) pairs use the audio belonging to the same clip;
negative (mis-aligned) pairs draw audio from a deterministically chosen
different clip and shift it by a random non-zero offset.

The default :class:`core.engine._DefaultTrainer` expects a single-tensor
observation. This adapter emits a ``dict`` observation, so users must
supply their own ``trainer=`` when running. See
``examples/av_sync.py`` for a worked example.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from adapters.base import BaseAdapter, Sample


class _AVSyncWrappedDataset(Dataset):
    """Dataset facade that yields aligned / mis-aligned audio-video pairs.

    Roughly half of the indices return aligned (positive) pairs; the
    other half return negative pairs whose audio comes from a different
    clip and is shifted by a non-zero random offset. The decision is
    deterministic per-index given the configured seed so the same
    indices always return the same pair across epochs.
    """

    def __init__(
        self,
        adapter: "AudioVideoSyncAdapter",
        underlying: Any,
        split: str,
    ):
        self.adapter = adapter
        self.underlying = underlying
        self.split = split
        self._rng = random.Random(adapter.seed)
        # Precompute deterministic alignment decisions, partners and
        # shifts so the dataset is reproducible across workers.
        n = len(underlying)
        self._decisions: list[dict] = []
        for index in range(n):
            local_rng = random.Random((int(adapter.seed) * 1_000_003) ^ int(index))
            aligned = local_rng.random() < 0.5
            if aligned:
                self._decisions.append({"aligned": True, "partner": index, "shift": 0})
                continue
            if n <= 1:
                # Cannot draw a different clip; degrade to aligned.
                self._decisions.append({"aligned": True, "partner": index, "shift": 0})
                continue
            partner = local_rng.randrange(n - 1)
            if partner >= index:
                partner += 1
            # Ensure a non-zero audio shift for negative pairs.
            shift = local_rng.randint(1, max(1, adapter.max_audio_shift))
            if local_rng.random() < 0.5:
                shift = -shift
            self._decisions.append(
                {"aligned": False, "partner": partner, "shift": shift}
            )

    def __len__(self) -> int:
        return len(self.underlying)

    def __getitem__(self, index: int) -> dict:
        decision = self._decisions[index]
        video, audio_self, info_self = self.adapter._unpack_clip(self.underlying[index])
        if decision["aligned"]:
            audio = audio_self
            shift = 0
        else:
            _, audio_other, _ = self.adapter._unpack_clip(
                self.underlying[decision["partner"]]
            )
            audio = self.adapter._shift_audio(audio_other, decision["shift"])
            shift = decision["shift"]
        sample = self.adapter._make_sample(
            video=video,
            audio=audio,
            aligned=decision["aligned"],
            split=self.split,
            index=index,
            shift=shift,
            info=info_self,
        )
        return sample.as_dict()


class AudioVideoSyncAdapter(BaseAdapter):
    """Wrap ``torchvision.datasets.UCF101`` for audio-video alignment.

    Output schema::

        Sample(observation={"video": Tensor, "audio": Tensor},
               target=int(aligned),
               metadata={"clip_id": ..., "audio_shift": int, ...})

    UCF101 needs both a video root and an annotation root. They are
    sourced from ``node_spec["video_root"]`` / ``node_spec["annotation_path"]``
    when provided; otherwise they default to subdirectories of the
    adapter's effective data root.
    """

    DEFAULT_MAX_AUDIO_SHIFT = 8000  # samples; with 16 kHz audio ≈ 0.5s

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
        self.max_audio_shift = int(
            node_spec.get("max_audio_shift", self.DEFAULT_MAX_AUDIO_SHIFT)
        )
        self._split_cache: dict[str, Any] = {}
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
            self._build_split(split)
        return _AVSyncWrappedDataset(self, self._split_cache[split], split)

    def get_dataloader(
        self, split: str, batch_size: int = 32, shuffle: bool = True
    ) -> DataLoader:
        if split != "train":
            shuffle = False
        return DataLoader(
            self.get_dataset(split),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=_collate_av_samples,
            **self._dataloader_kwargs,
        )

    def get_sample(self, split: str, index: int) -> Sample:
        dataset = self.get_dataset(split)
        return Sample(**_strip_collate_keys(dataset[index]))

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_split(self, split: str) -> None:
        try:
            from torchvision.datasets import UCF101
        except ImportError as exc:  # pragma: no cover - torchvision is required.
            raise ImportError(
                "AudioVideoSyncAdapter requires torchvision."
            ) from exc

        # Resolve roots. We never download UCF101 automatically — the
        # user is expected to point at a pre-downloaded copy through the
        # node spec or the runbook.
        root_base = Path(self._effective_root).expanduser()
        video_root = Path(
            self.node_spec.get("video_root", root_base / "UCF101" / "videos")
        ).expanduser()
        annotation_path = Path(
            self.node_spec.get(
                "annotation_path", root_base / "UCF101" / "ucfTrainTestlist"
            )
        ).expanduser()
        frames_per_clip = int(self.node_spec.get("frames_per_clip", 16))
        step_between_clips = int(self.node_spec.get("step_between_clips", 1))
        fold = int(self.node_spec.get("fold", 1))
        train = split != "test"
        self._split_cache[split] = UCF101(
            root=str(video_root),
            annotation_path=str(annotation_path),
            frames_per_clip=frames_per_clip,
            step_between_clips=step_between_clips,
            fold=fold,
            train=train,
        )

    def _unpack_clip(self, clip: Any) -> tuple[torch.Tensor, torch.Tensor, Any]:
        """Normalise a raw UCF101 sample into ``(video, audio, info)``.

        ``torchvision.datasets.UCF101.__getitem__`` returns a 3- or 4-tuple
        depending on the torchvision version, usually::

            (video, audio, label)
            (video, audio, info, label)
        """
        if isinstance(clip, dict):
            video = clip.get("video")
            audio = clip.get("audio")
            info = clip.get("info", clip.get("label"))
            return self._coerce_video(video), self._coerce_audio(audio), info
        if len(clip) == 4:
            video, audio, info, _label = clip
        elif len(clip) == 3:
            video, audio, info = clip
        else:
            raise ValueError(
                f"Unsupported UCF101 sample arity {len(clip)}; "
                "expected 3- or 4-tuple."
            )
        return self._coerce_video(video), self._coerce_audio(audio), info

    def _coerce_video(self, video: Any) -> torch.Tensor:
        if not isinstance(video, torch.Tensor):
            video = torch.as_tensor(video)
        return video.to(torch.float32)

    def _coerce_audio(self, audio: Any) -> torch.Tensor:
        if not isinstance(audio, torch.Tensor):
            audio = torch.as_tensor(audio)
        return audio.to(torch.float32)

    def _shift_audio(self, audio: torch.Tensor, shift: int) -> torch.Tensor:
        """Roll the audio along the time axis by ``shift`` samples.

        ``torch.roll`` preserves shape, which is what downstream models
        expect; the wrap-around is acceptable for synthetic negative
        pairs because the alignment signal is destroyed regardless.
        """
        if shift == 0 or audio.numel() == 0:
            return audio
        axis = -1
        return torch.roll(audio, shifts=int(shift), dims=axis)

    def _make_sample(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        aligned: bool,
        split: str,
        index: int,
        shift: int,
        info: Any,
    ) -> Sample:
        clip_id = None
        if isinstance(info, dict):
            clip_id = info.get("video_path") or info.get("clip_id")
        return Sample(
            observation={"video": video, "audio": audio},
            target=int(bool(aligned)),
            metadata={
                "node_id": self.node_spec["id"],
                "node_version": self.node_spec["version"],
                "split": split,
                "index": index,
                "audio_shift": int(shift),
                "clip_id": clip_id if clip_id is not None else index,
            },
        )

    @staticmethod
    def _validate_split(split: str) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")


def _strip_collate_keys(sample_dict: dict) -> dict:
    """Drop fields that ``Sample(**...)`` does not accept."""
    keep = {"observation", "target", "metadata", "reward", "done", "next_observation"}
    return {key: value for key, value in sample_dict.items() if key in keep}


def _collate_av_samples(batch: list[dict]) -> dict:
    """Collate function for dict-of-tensor observations.

    ``torch.utils.data._utils.collate.default_collate`` cannot stack the
    ``dict`` observation directly, so we collate each modality
    independently.
    """
    video = torch.stack([sample["observation"]["video"] for sample in batch])
    audio = torch.stack([sample["observation"]["audio"] for sample in batch])
    targets = torch.tensor([sample["target"] for sample in batch], dtype=torch.long)
    metadata = [sample["metadata"] for sample in batch]
    return {
        "observation": {"video": video, "audio": audio},
        "target": targets,
        "metadata": metadata,
        "reward": torch.tensor([sample.get("reward", 0.0) for sample in batch]),
        "done": torch.tensor([sample.get("done", False) for sample in batch]),
        "next_observation": None,
    }
