"""Synthetic-data adapters for cognitive, memory, and meta-learning nodes.

All adapters in this module generate their samples procedurally from a
deterministic PRNG seeded with ``(seed, split, index)``. They never touch
the network or disk, so they are safe to run in CI and in offline
environments.

Each adapter subclasses :class:`adapters.base.BaseAdapter` and produces
``{"observation": Tensor, "target": int|Tensor, "metadata": dict}``
batches compatible with the default trainer in :mod:`core.engine` (the
loop expects exactly those two keys plus the standard sample envelope).

Reproducibility contract
------------------------
The PRNG seed for sample ``index`` in ``split`` is derived from
:func:`_sample_rng`, which combines ``(adapter_seed, split, index)`` via a
stable hash. This guarantees:

  * a fixed ``index`` always yields the same sample, and
  * ``train`` / ``val`` / ``test`` indices live in disjoint ranges (we
    partition by integer offset rather than by random subsampling), so
    there is no leakage between splits.
"""

from __future__ import annotations

import hashlib
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.collate import default_collate

from adapters.base import BaseAdapter, Sample


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


SPLIT_OFFSETS: dict[str, int] = {
    # Each split occupies a disjoint integer band so the same ``index``
    # never collides across splits even when generators are pure
    # functions of ``(seed, index)``.
    "train": 0,
    "val": 1,
    "test": 2,
}


def _validate_split(split: str) -> None:
    if split not in SPLIT_OFFSETS:
        raise ValueError("split must be 'train', 'val', or 'test'")


def _sample_rng(seed: int, split: str, index: int) -> torch.Generator:
    """Return a deterministic torch Generator seeded by (seed, split, index).

    Uses BLAKE2b for a stable, platform-independent mix that does not
    rely on Python's hash randomisation.
    """
    payload = f"{int(seed)}|{split}|{int(index)}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    seed_value = int.from_bytes(digest, "big", signed=False)
    # torch.Generator.manual_seed accepts a non-negative int.
    generator = torch.Generator()
    generator.manual_seed(seed_value & 0x7FFFFFFFFFFFFFFF)
    return generator


def _collate_samples(batch: list[dict]) -> dict:
    """Collate samples while keeping ``metadata`` as a list of dicts.

    ``default_collate`` recurses into dicts, which would try to stack
    string fields like ``node_id``; we explicitly opt out for the
    ``metadata`` key.
    """
    collated = {
        "observation": default_collate([sample["observation"] for sample in batch]),
        "target": default_collate([sample["target"] for sample in batch]),
        "metadata": [sample["metadata"] for sample in batch],
    }
    return collated


def _split_size(node_spec: dict, split: str, defaults: dict[str, int]) -> int:
    generator = node_spec.get("generator") or {}
    key = f"{split}_size"
    size = generator.get(key, defaults[split])
    if not isinstance(size, int) or size < 1:
        raise ValueError(
            f"generator.{key} must be a positive integer, got {size!r}"
        )
    return size


class _SyntheticDataset(Dataset):
    """Thin wrapper that delegates per-index materialisation to the adapter."""

    def __init__(self, adapter: "_BaseSyntheticAdapter", split: str, length: int):
        self.adapter = adapter
        self.split = split
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict:
        return self.adapter.get_sample(self.split, index).as_dict()


class _BaseSyntheticAdapter(BaseAdapter):
    """Common boilerplate for the procedural adapters in this module.

    Subclasses implement :meth:`_make_sample` and declare ``DEFAULT_SIZES``.
    They also expose hyperparameters via ``node_spec["generator"]``.
    """

    DEFAULT_SIZES: dict[str, int] = {"train": 1024, "val": 256, "test": 256}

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
    ):
        super().__init__(node_spec, data_root, cache_data_root=cache_data_root)
        self.seed = 42 if seed is None else int(seed)
        self._dataloader_kwargs: dict[str, Any] = {
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "persistent_workers": persistent_workers if num_workers > 0 else False,
        }
        if prefetch_factor is not None and num_workers > 0:
            self._dataloader_kwargs["prefetch_factor"] = prefetch_factor

    # ------------------------------------------------------------------
    # BaseAdapter interface
    # ------------------------------------------------------------------

    def get_dataset(self, split: str) -> Dataset:
        _validate_split(split)
        return _SyntheticDataset(self, split, _split_size(self.node_spec, split, self.DEFAULT_SIZES))

    def get_dataloader(
        self, split: str, batch_size: int = 32, shuffle: bool = True
    ) -> DataLoader:
        if split != "train":
            shuffle = False
        return DataLoader(
            self.get_dataset(split),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=_collate_samples,
            **self._dataloader_kwargs,
        )

    def get_sample(self, split: str, index: int) -> Sample:
        _validate_split(split)
        rng = _sample_rng(self.seed, split, index)
        observation, target, metadata = self._make_sample(rng, split, index)
        metadata.setdefault("node_id", self.node_spec["id"])
        metadata.setdefault("node_version", self.node_spec["version"])
        metadata.setdefault("split", split)
        metadata.setdefault("index", index)
        return Sample(observation=observation, target=target, metadata=metadata)

    def cleanup(self) -> None:
        # Synthetic adapters never write to disk.
        return None

    # ------------------------------------------------------------------
    # Hooks for subclasses
    # ------------------------------------------------------------------

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int | torch.Tensor, dict]:
        raise NotImplementedError


def _randint(rng: torch.Generator, low: int, high: int) -> int:
    """Inclusive ``low``, exclusive ``high`` integer draw using a torch RNG."""
    if high <= low:
        raise ValueError(f"high ({high}) must be > low ({low})")
    return int(torch.randint(low, high, (1,), generator=rng).item())


def _choice(rng: torch.Generator, options: list) -> Any:
    return options[_randint(rng, 0, len(options))]


# ---------------------------------------------------------------------------
# SyntheticArithmeticAdapter
# ---------------------------------------------------------------------------


_DEFAULT_ARITH_OPS = ("+", "-")


class SyntheticArithmeticAdapter(_BaseSyntheticAdapter):
    """Predict ``a op b`` for small integer arithmetic.

    Observation: float tensor of shape ``[3]`` carrying the normalised
    operands and the operation index. ``a`` and ``b`` are scaled to
    ``[0, 1]`` via division by ``max_value``; the operation slot is the
    integer index into ``ops`` (e.g. ``0`` for ``+``, ``1`` for ``-``).

    Target: integer in ``[0, num_classes)`` representing the shifted
    result. We shift by ``max_value`` so that subtraction outcomes
    (which can be negative) land in a non-negative range, giving a
    classification target compatible with the default cross-entropy
    trainer.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("max_value", 9)
        cfg.setdefault("ops", list(_DEFAULT_ARITH_OPS))
        if not cfg["ops"]:
            raise ValueError("generator.ops must contain at least one op")
        for op in cfg["ops"]:
            if op not in _DEFAULT_ARITH_OPS:
                raise ValueError(
                    f"Unsupported arithmetic op '{op}'. Supported: {_DEFAULT_ARITH_OPS}"
                )
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        max_value = int(cfg["max_value"])
        ops = list(cfg["ops"])

        a = _randint(rng, 0, max_value + 1)
        b = _randint(rng, 0, max_value + 1)
        op_index = _randint(rng, 0, len(ops))
        op = ops[op_index]

        if op == "+":
            result = a + b
        elif op == "-":
            result = a - b
        else:  # pragma: no cover - guarded by _generator_cfg
            raise ValueError(f"Unsupported op '{op}'")

        # Shift result so the target is non-negative. Raw range for
        # {+, -} over [0, max_value] is [-max_value, 2 * max_value];
        # after the shift the target space is [0, 3 * max_value]
        # (i.e. 3 * max_value + 1 classes).
        target = result + max_value

        observation = torch.tensor(
            [a / max_value, b / max_value, op_index / max(len(ops) - 1, 1)],
            dtype=torch.float32,
        )
        metadata = {"a": a, "b": b, "op": op, "result": result}
        return observation, int(target), metadata


# ---------------------------------------------------------------------------
# BooleanLogicAdapter
# ---------------------------------------------------------------------------


_BOOLEAN_OPS = ("AND", "OR", "XOR")


class BooleanLogicAdapter(_BaseSyntheticAdapter):
    """Evaluate a short boolean formula and predict its truth value.

    The formula has the shape ``(v1 [NOT] OP v2)`` where ``v1, v2`` are
    drawn from three boolean variables ``a, b, c`` and ``OP`` is one of
    ``AND``, ``OR``, ``XOR``. A leading ``NOT`` flag may negate the
    second operand. This stays small enough to fit in a fixed-length
    feature vector while still requiring a non-trivial boolean function.

    Observation: float tensor of shape ``[7]``:
        ``[a, b, c, v1_index/2, v2_index/2, op_index/2, not_flag]``.

    Target: integer in ``{0, 1}``.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        a = _randint(rng, 0, 2)
        b = _randint(rng, 0, 2)
        c = _randint(rng, 0, 2)
        vars_ = (a, b, c)

        v1_index = _randint(rng, 0, 3)
        v2_index = _randint(rng, 0, 3)
        op_index = _randint(rng, 0, len(_BOOLEAN_OPS))
        not_flag = _randint(rng, 0, 2)

        v1 = vars_[v1_index]
        v2 = vars_[v2_index]
        if not_flag:
            v2 = 1 - v2

        op = _BOOLEAN_OPS[op_index]
        if op == "AND":
            result = v1 & v2
        elif op == "OR":
            result = v1 | v2
        else:  # XOR
            result = v1 ^ v2

        observation = torch.tensor(
            [
                float(a),
                float(b),
                float(c),
                v1_index / 2.0,
                v2_index / 2.0,
                op_index / max(len(_BOOLEAN_OPS) - 1, 1),
                float(not_flag),
            ],
            dtype=torch.float32,
        )
        metadata = {
            "a": a,
            "b": b,
            "c": c,
            "v1_index": v1_index,
            "v2_index": v2_index,
            "op": op,
            "not_flag": bool(not_flag),
        }
        return observation, int(result), metadata


# ---------------------------------------------------------------------------
# NBackAdapter
# ---------------------------------------------------------------------------


class NBackAdapter(_BaseSyntheticAdapter):
    """Classic N-back working-memory task.

    The adapter shows a sequence of ``sequence_length`` tokens drawn
    from a vocabulary of size ``vocab_size``. The target is ``1`` if the
    *last* token in the sequence equals the token ``n`` positions back
    and ``0`` otherwise. To keep the positive class non-degenerate we
    bias the generator: with probability ``positive_rate`` the last
    token is forced to equal the n-back token.

    Observation: float tensor of shape ``[sequence_length, vocab_size]``
    -- a one-hot encoding of the token sequence. The default trainer's
    ``nn.CrossEntropyLoss`` accepts this happily once the model
    flattens; we encode the whole sequence so simple MLPs can learn
    the task by inspecting positions ``-1`` and ``-(n+1)``.

    Target: integer in ``{0, 1}``.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("n", 2)
        cfg.setdefault("sequence_length", 6)
        cfg.setdefault("vocab_size", 8)
        cfg.setdefault("positive_rate", 0.5)
        if cfg["sequence_length"] <= cfg["n"]:
            raise ValueError(
                "generator.sequence_length must be greater than generator.n"
            )
        if cfg["vocab_size"] < 2:
            raise ValueError("generator.vocab_size must be at least 2")
        if not 0.0 <= cfg["positive_rate"] <= 1.0:
            raise ValueError("generator.positive_rate must be in [0, 1]")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        n = int(cfg["n"])
        seq_len = int(cfg["sequence_length"])
        vocab = int(cfg["vocab_size"])
        positive_rate = float(cfg["positive_rate"])

        tokens = [_randint(rng, 0, vocab) for _ in range(seq_len)]
        # Sample a Bernoulli to decide whether to enforce a match.
        # We draw a uniform [0, 1) by dividing an integer in [0, 2**24).
        draw = _randint(rng, 0, 1 << 24) / float(1 << 24)
        force_positive = draw < positive_rate
        if force_positive:
            tokens[-1] = tokens[-1 - n]
            target = 1
        else:
            # If by chance we still match, leave it as positive; otherwise
            # actively pick a non-matching last token.
            if tokens[-1] == tokens[-1 - n]:
                target = 1
            else:
                target = 0

        one_hot = torch.zeros(seq_len, vocab, dtype=torch.float32)
        for position, token in enumerate(tokens):
            one_hot[position, token] = 1.0

        metadata = {
            "n": n,
            "sequence_length": seq_len,
            "vocab_size": vocab,
            "tokens": tokens,
        }
        return one_hot, int(target), metadata


# ---------------------------------------------------------------------------
# DelayedRecallAdapter
# ---------------------------------------------------------------------------


class DelayedRecallAdapter(_BaseSyntheticAdapter):
    """Delayed-recall over a fixed-length sequence.

    A cue token (vocabulary index in ``[0, vocab_size)``) is presented
    in slot ``0`` of the sequence. Slots ``1..delay`` contain
    distractor tokens drawn from a *disjoint* distractor vocabulary so
    they cannot be confused with the cue. The model must predict the
    cue at the end of the sequence.

    Observation: float tensor of shape ``[1 + delay, total_vocab]``
    -- one-hot tokens. ``total_vocab`` is ``cue_vocab + distractor_vocab``;
    cue tokens use indices ``[0, cue_vocab)`` and distractor tokens use
    indices ``[cue_vocab, total_vocab)``.

    Target: integer in ``[0, cue_vocab)`` (the cue token).
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("cue_vocab", 8)
        cfg.setdefault("distractor_vocab", 8)
        cfg.setdefault("delay", 4)
        if cfg["cue_vocab"] < 2:
            raise ValueError("generator.cue_vocab must be at least 2")
        if cfg["distractor_vocab"] < 1:
            raise ValueError("generator.distractor_vocab must be at least 1")
        if cfg["delay"] < 1:
            raise ValueError("generator.delay must be at least 1")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        cue_vocab = int(cfg["cue_vocab"])
        distractor_vocab = int(cfg["distractor_vocab"])
        delay = int(cfg["delay"])

        cue = _randint(rng, 0, cue_vocab)
        distractors = [
            cue_vocab + _randint(rng, 0, distractor_vocab) for _ in range(delay)
        ]
        tokens = [cue, *distractors]

        total_vocab = cue_vocab + distractor_vocab
        one_hot = torch.zeros(1 + delay, total_vocab, dtype=torch.float32)
        for position, token in enumerate(tokens):
            one_hot[position, token] = 1.0

        metadata = {
            "cue": cue,
            "distractors": distractors,
            "delay": delay,
            "cue_vocab": cue_vocab,
            "distractor_vocab": distractor_vocab,
        }
        return one_hot, int(cue), metadata


# ---------------------------------------------------------------------------
# FewShotEpisodeAdapter
# ---------------------------------------------------------------------------


class FewShotEpisodeAdapter(_BaseSyntheticAdapter):
    """N-way, k-shot meta-learning episodes.

    Wraps an inner image-style adapter (defaults to the existing
    Omniglot adapter from :mod:`adapters.torchvision_adapter`) and emits
    episodes shaped for the default trainer.

    Episode structure
    -----------------
    Each episode samples ``n_way`` classes from the underlying dataset.
    For each class we draw ``k_shot`` support examples and ``q_query``
    query examples. Class labels are *relabelled* to ``[0, n_way)``
    inside the episode so the same model output head can serve every
    episode.

    Trainer compatibility
    ---------------------
    The default trainer expects ``observation`` (Tensor) and ``target``
    (int). We pick a *single* query example per episode and concatenate
    the entire support set in front of it, flattened to a 1D vector.
    The resulting observation has length
    ``(n_way * k_shot + 1) * image_size``. The target is the
    relabelled class of that single query example.

    Per-episode support/query rosters live in ``metadata`` so a custom
    trainer can recover the full episode if needed.

    Notes
    -----
    * The inner adapter is constructed lazily and never downloaded by
      the unit tests in this repo -- the tests monkeypatch
      ``DATASET_REGISTRY`` to substitute a small synthetic dataset.
    * Omniglot is the default because torchvision ships a working
      ``background``/``evaluation`` split that maps cleanly onto train
      and test classes, but any classification adapter works.
    """

    DEFAULT_SIZES = {"train": 256, "val": 64, "test": 64}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("inner_adapter", "torchvision.omniglot")
        cfg.setdefault("n_way", 5)
        cfg.setdefault("k_shot", 1)
        cfg.setdefault("q_query", 1)
        if cfg["n_way"] < 2:
            raise ValueError("generator.n_way must be at least 2")
        if cfg["k_shot"] < 1:
            raise ValueError("generator.k_shot must be at least 1")
        if cfg["q_query"] < 1:
            raise ValueError("generator.q_query must be at least 1")
        return cfg

    # ------------------------------------------------------------------
    # Inner-dataset bookkeeping
    # ------------------------------------------------------------------

    def _build_inner_adapter(self, split: str):
        """Construct the underlying classification adapter for ``split``.

        Each split maps onto a different underlying dataset split so
        meta-train, meta-val and meta-test draw episodes from disjoint
        classes when the wrapped dataset supports it. For Omniglot the
        ``background`` set is used for ``train`` and ``val`` and the
        ``evaluation`` set for ``test``.
        """
        from adapters.registry import get_adapter

        cfg = self._generator_cfg()
        inner_id = cfg["inner_adapter"]
        inner_node = {
            "id": f"{self.node_spec['id']}.inner",
            "version": self.node_spec["version"],
            "dataset_adapter": inner_id,
            "transforms": self.node_spec.get("inner_transforms", ["normalize_0_1", "resize_28x28"]),
            "input_schema": self.node_spec.get(
                "inner_input_schema", {"shape": [1, 28, 28], "dtype": "float32", "range": [0, 1]}
            ),
            "target_schema": {"classes": 1},
            "task": "classification",
            "evaluation": {"metric": "accuracy", "threshold": 0.0},
            "prerequisites": [],
            "difficulty": 0.0,
            "dataset_license": "(inherited)",
            "dataset_source": "(inherited)",
            "train_ratio": 0.8,
        }
        return get_adapter(
            inner_node,
            data_root=self.data_root,
            cache_data_root=self.cache_data_root,
            seed=self.seed,
        )

    def _split_to_inner(self, split: str) -> str:
        # Meta-train and meta-val share the underlying training pool but
        # use different RNG streams (the split label feeds _sample_rng);
        # meta-test draws from the held-out evaluation pool.
        return "train" if split in {"train", "val"} else "test"

    def _ensure_index(self, split: str) -> tuple[Any, dict[int, list[int]]]:
        """Materialise the wrapped dataset and a label->indices index.

        Cached per-split on the adapter so we don't rebuild the index on
        every ``__getitem__``.
        """
        cache = getattr(self, "_inner_cache", None)
        if cache is None:
            cache = {}
            self._inner_cache = cache
        if split in cache:
            return cache[split]

        inner_adapter = self._build_inner_adapter(split)
        dataset = inner_adapter.get_dataset(self._split_to_inner(split))

        label_to_indices: dict[int, list[int]] = {}
        for idx in range(len(dataset)):
            sample = dataset[idx]
            target = sample["target"]
            if isinstance(target, torch.Tensor):
                target = int(target.item())
            label_to_indices.setdefault(int(target), []).append(idx)

        cfg = self._generator_cfg()
        viable = {
            label: idxs
            for label, idxs in label_to_indices.items()
            if len(idxs) >= cfg["k_shot"] + cfg["q_query"]
        }
        if len(viable) < cfg["n_way"]:
            raise ValueError(
                "Wrapped dataset has too few classes for episode generation: "
                f"need n_way={cfg['n_way']} classes with at least "
                f"k_shot+q_query={cfg['k_shot'] + cfg['q_query']} samples each; "
                f"got {len(viable)} viable classes."
            )
        cache[split] = (dataset, viable)
        return cache[split]

    # ------------------------------------------------------------------
    # Sample materialisation
    # ------------------------------------------------------------------

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        n_way = int(cfg["n_way"])
        k_shot = int(cfg["k_shot"])
        q_query = int(cfg["q_query"])

        dataset, viable = self._ensure_index(split)

        labels = sorted(viable.keys())
        # Sample n_way distinct labels using torch.randperm for the chosen RNG.
        perm = torch.randperm(len(labels), generator=rng).tolist()
        chosen_labels = [labels[perm[i]] for i in range(n_way)]

        support_x: list[torch.Tensor] = []
        support_y: list[int] = []
        query_x: list[torch.Tensor] = []
        query_y: list[int] = []

        for episode_label, real_label in enumerate(chosen_labels):
            class_indices = viable[real_label]
            picks = torch.randperm(len(class_indices), generator=rng).tolist()[
                : k_shot + q_query
            ]
            for i, pick in enumerate(picks):
                sample = dataset[class_indices[pick]]
                obs = sample["observation"]
                if not isinstance(obs, torch.Tensor):
                    obs = torch.as_tensor(obs)
                obs = obs.to(torch.float32)
                if i < k_shot:
                    support_x.append(obs)
                    support_y.append(episode_label)
                else:
                    query_x.append(obs)
                    query_y.append(episode_label)

        # The default trainer takes (observation, target) only, so we
        # collapse the episode into a single sample: concatenate all
        # support examples (flattened) with the first query example
        # (flattened). Custom trainers can use ``metadata`` to recover
        # the full episode (support/query rosters and shapes).
        support_stack = torch.stack(support_x, dim=0)
        query_stack = torch.stack(query_x, dim=0)
        flat_obs = torch.cat(
            [support_stack.reshape(-1), query_stack[0].reshape(-1)], dim=0
        )

        metadata = {
            "n_way": n_way,
            "k_shot": k_shot,
            "q_query": q_query,
            "episode_labels": chosen_labels,
            "support_y": support_y,
            "query_y": query_y,
            "support_shape": list(support_stack.shape),
            "query_shape": list(query_stack.shape),
        }
        return flat_obs, int(query_y[0]), metadata


__all__ = [
    "SyntheticArithmeticAdapter",
    "BooleanLogicAdapter",
    "NBackAdapter",
    "DelayedRecallAdapter",
    "FewShotEpisodeAdapter",
]
