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
import math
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


# ---------------------------------------------------------------------------
# CompareCountsAdapter
# ---------------------------------------------------------------------------


class CompareCountsAdapter(_BaseSyntheticAdapter):
    """Predict which of two bit vectors has the larger sum.

    Observation: float tensor of shape ``[2, vector_length]`` — two stacked
    binary vectors with entries in ``{0.0, 1.0}``.

    Target: integer in ``{0, 1, 2}`` for ``left > right``, ``right > left``,
    and ``left == right`` respectively. The ``equal`` class is boosted by a
    Bernoulli at ``equal_rate`` so it does not collapse to its incidental
    rate (which is small for the default ``vector_length=16``).
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("vector_length", 16)
        cfg.setdefault("equal_rate", 0.15)
        if int(cfg["vector_length"]) < 2:
            raise ValueError("generator.vector_length must be at least 2")
        if not 0.0 <= float(cfg["equal_rate"]) <= 1.0:
            raise ValueError("generator.equal_rate must be in [0, 1]")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        L = int(cfg["vector_length"])
        equal_rate = float(cfg["equal_rate"])

        draw = _randint(rng, 0, 1 << 24) / float(1 << 24)
        force_equal = draw < equal_rate

        left = torch.randint(0, 2, (L,), generator=rng, dtype=torch.float32)
        if force_equal:
            # Build right by permuting left so the sums are equal but the
            # bit patterns may differ.
            perm = torch.randperm(L, generator=rng)
            right = left[perm].clone()
        else:
            right = torch.randint(0, 2, (L,), generator=rng, dtype=torch.float32)

        left_sum = int(left.sum().item())
        right_sum = int(right.sum().item())
        if left_sum > right_sum:
            target = 0
        elif right_sum > left_sum:
            target = 1
        else:
            target = 2

        observation = torch.stack([left, right], dim=0)
        metadata = {
            "left_count": left_sum,
            "right_count": right_sum,
            "vector_length": L,
            "forced_equal": bool(force_equal),
        }
        return observation, int(target), metadata


# ---------------------------------------------------------------------------
# EstimateCountAdapter
# ---------------------------------------------------------------------------


class EstimateCountAdapter(_BaseSyntheticAdapter):
    """Estimate the bucket containing the number of 1s in a bit vector.

    Observation: float tensor of shape ``[vector_length]`` — a binary vector.

    Target: bucket index in ``[0, num_buckets)``. The generator first chooses
    a bucket uniformly at random, then samples a count uniformly inside that
    bucket, then scatters that many 1s into the vector. This forces a
    balanced target distribution rather than the binomial peak at
    ``vector_length / 2`` that i.i.d. sampling would produce.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("vector_length", 16)
        cfg.setdefault("num_buckets", 5)
        L = int(cfg["vector_length"])
        B = int(cfg["num_buckets"])
        if L + 1 < B:
            raise ValueError(
                "generator.vector_length + 1 must be at least num_buckets so each "
                "bucket has at least one valid count"
            )
        if B < 2:
            raise ValueError("generator.num_buckets must be at least 2")
        return cfg

    @staticmethod
    def _bucket_edges(vector_length: int, num_buckets: int) -> list[tuple[int, int]]:
        """Partition the inclusive range [0, vector_length] into num_buckets
        contiguous integer bands. Earlier buckets absorb the remainder so the
        partition is deterministic."""
        total = vector_length + 1
        base = total // num_buckets
        rem = total % num_buckets
        edges: list[tuple[int, int]] = []
        start = 0
        for i in range(num_buckets):
            width = base + (1 if i < rem else 0)
            end = start + width - 1
            edges.append((start, end))
            start = end + 1
        return edges

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        L = int(cfg["vector_length"])
        B = int(cfg["num_buckets"])

        edges = self._bucket_edges(L, B)
        bucket = _randint(rng, 0, B)
        lo, hi = edges[bucket]
        count = _randint(rng, lo, hi + 1)

        perm = torch.randperm(L, generator=rng)
        observation = torch.zeros(L, dtype=torch.float32)
        if count > 0:
            observation[perm[:count]] = 1.0

        metadata = {
            "count": int(count),
            "bucket": int(bucket),
            "vector_length": L,
            "num_buckets": B,
            "bucket_range": [int(lo), int(hi)],
        }
        return observation, int(bucket), metadata


# ---------------------------------------------------------------------------
# PeriodicityDetectionAdapter
# ---------------------------------------------------------------------------


class PeriodicityDetectionAdapter(_BaseSyntheticAdapter):
    """Classify the dominant period of a noisy 1D sinusoid.

    Observation: float tensor of shape ``[sequence_length]`` — the
    normalised signal ``sin(2π t / period + phase) + noise_std * ε`` rescaled
    so the peak magnitude is 1.

    Target: integer index of the chosen period within ``periods``.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("sequence_length", 64)
        cfg.setdefault("periods", [4, 6, 8, 12, 16])
        cfg.setdefault("noise_std", 0.3)
        L = int(cfg["sequence_length"])
        periods = list(cfg["periods"])
        if len(periods) < 2:
            raise ValueError("generator.periods must contain at least 2 values")
        for p in periods:
            if int(p) < 2:
                raise ValueError("each period must be >= 2")
            if int(p) * 2 > L:
                raise ValueError(
                    f"period {p} too large for sequence_length {L}; "
                    f"need 2 * period <= sequence_length"
                )
        if float(cfg["noise_std"]) < 0:
            raise ValueError("generator.noise_std must be >= 0")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        L = int(cfg["sequence_length"])
        periods = [int(p) for p in cfg["periods"]]
        noise_std = float(cfg["noise_std"])

        idx = _randint(rng, 0, len(periods))
        period = float(periods[idx])
        phase_unit = float(_randint(rng, 0, 1 << 24)) / float(1 << 24)
        phase = phase_unit * 2.0 * math.pi

        t = torch.arange(L, dtype=torch.float32)
        signal = torch.sin(2.0 * math.pi * t / period + phase)
        if noise_std > 0:
            noise = torch.randn(L, generator=rng) * noise_std
            signal = signal + noise
        peak = signal.abs().max().clamp(min=1e-6)
        signal = signal / peak

        metadata = {
            "period": periods[idx],
            "period_index": int(idx),
            "phase": float(phase),
            "sequence_length": L,
            "noise_std": noise_std,
        }
        return signal, int(idx), metadata


# ---------------------------------------------------------------------------
# NextEventPredictionAdapter
# ---------------------------------------------------------------------------


class NextEventPredictionAdapter(_BaseSyntheticAdapter):
    """Predict the next event class in an interleaved discrete event stream.

    Each sample simulates ``num_generators`` periodic event sources. Each
    source has its own period (drawn from ``period_range``) and emits events
    of a fixed class equal to its index mod ``vocab_size``. Inter-event
    intervals are jittered by ``±jitter``.

    Observation: float tensor of shape ``[history_length, vocab_size + 1]``.
    Channels ``[0, vocab_size)`` are a one-hot of the historical event
    class; channel ``vocab_size`` is the inter-event interval since the
    previous event, divided by ``period_range[1] + jitter`` so it lies in
    ``[0, 1]``.

    Target: integer in ``[0, vocab_size)`` — the class of the next event.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("history_length", 16)
        cfg.setdefault("vocab_size", 4)
        cfg.setdefault("num_generators", 3)
        cfg.setdefault("period_range", [3, 8])
        cfg.setdefault("jitter", 1)
        if int(cfg["history_length"]) < 2:
            raise ValueError("generator.history_length must be at least 2")
        if int(cfg["vocab_size"]) < 2:
            raise ValueError("generator.vocab_size must be at least 2")
        if int(cfg["num_generators"]) < 1:
            raise ValueError("generator.num_generators must be at least 1")
        pr = list(cfg["period_range"])
        if len(pr) != 2 or int(pr[0]) < 2 or int(pr[1]) < int(pr[0]):
            raise ValueError(
                "generator.period_range must be [min, max] with 2 <= min <= max"
            )
        if int(cfg["jitter"]) < 0:
            raise ValueError("generator.jitter must be >= 0")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        H = int(cfg["history_length"])
        V = int(cfg["vocab_size"])
        G = int(cfg["num_generators"])
        pmin = int(cfg["period_range"][0])
        pmax = int(cfg["period_range"][1])
        jitter = int(cfg["jitter"])

        gen_periods = [_randint(rng, pmin, pmax + 1) for _ in range(G)]
        gen_classes = [g % V for g in range(G)]
        # Stagger each generator's first event so the streams desynchronise.
        next_times = [_randint(rng, 0, gen_periods[g] + 1) for g in range(G)]

        # Need H + 1 events plus a real predecessor for the first observation
        # row's interval, so simulate at least H + 2 events.
        target_count = H + 1
        buffer_size = target_count + 1
        events: list[tuple[int, int]] = []
        while len(events) < buffer_size + 4:
            g_min = min(range(G), key=lambda g: next_times[g])
            t = next_times[g_min]
            events.append((int(t), int(gen_classes[g_min])))
            interval = gen_periods[g_min]
            if jitter > 0:
                interval += _randint(rng, -jitter, jitter + 1)
            interval = max(1, interval)
            next_times[g_min] = t + interval

        kept = events[-buffer_size:]
        intervals = [kept[i][0] - kept[i - 1][0] for i in range(1, len(kept))]
        # kept[1:] are the observation+target events; intervals[i] is the gap
        # between kept[i] and kept[i-1], so intervals aligns 1-to-1 with
        # observation/target events.
        observation_events = kept[1:]

        max_interval = float(pmax + jitter)
        if max_interval <= 0:
            max_interval = 1.0

        obs = torch.zeros(H, V + 1, dtype=torch.float32)
        for i in range(H):
            class_id = observation_events[i][1]
            obs[i, class_id] = 1.0
            obs[i, V] = min(intervals[i], int(max_interval)) / max_interval

        target_class = observation_events[-1][1]

        metadata = {
            "history_length": H,
            "vocab_size": V,
            "num_generators": G,
            "gen_periods": gen_periods,
            "gen_classes": gen_classes,
            "target_class": int(target_class),
            "max_interval": float(max_interval),
        }
        return obs, int(target_class), metadata


# ---------------------------------------------------------------------------
# CopycatAnalogyAdapter
# ---------------------------------------------------------------------------


class CopycatAnalogyAdapter(_BaseSyntheticAdapter):
    """Single-token Copycat-style analogy: a → b :: c → ?

    Each sample draws a rule from a fixed family, then samples ``a`` and
    ``c`` independently. The right-hand sides are ``b = rule(a)`` and
    ``d = rule(c)``. The model sees ``(a, b, c)`` and must predict ``d``.

    Because ``b = rule(a)`` is in the input, the rule is fully recoverable
    from the observation. This is what makes the node *solvable* rather
    than a wishful "discover an unstated rule" task.

    Observation: float tensor of shape ``[3, alphabet_size]`` — one-hot
    encodings of ``a``, ``b``, ``c``.

    Target: integer in ``[0, alphabet_size)`` — the letter ``d``.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}
    RULES = ("identity", "successor", "predecessor", "shift_by_k")

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("alphabet_size", 16)
        cfg.setdefault("shift_k", 2)
        N = int(cfg["alphabet_size"])
        if N < 4:
            raise ValueError("generator.alphabet_size must be at least 4")
        k = int(cfg["shift_k"])
        if not 1 <= k < N:
            raise ValueError("generator.shift_k must be in [1, alphabet_size)")
        return cfg

    @staticmethod
    def _apply_rule(rule_idx: int, x: int, N: int, k: int) -> int:
        if rule_idx == 0:
            return x
        if rule_idx == 1:
            return (x + 1) % N
        if rule_idx == 2:
            return (x - 1) % N
        if rule_idx == 3:
            return (x + k) % N
        raise ValueError(f"unknown rule index {rule_idx}")

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        N = int(cfg["alphabet_size"])
        k = int(cfg["shift_k"])
        rule_idx = _randint(rng, 0, len(self.RULES))

        a = _randint(rng, 0, N)
        b = self._apply_rule(rule_idx, a, N, k)
        c = _randint(rng, 0, N)
        d = self._apply_rule(rule_idx, c, N, k)

        obs = torch.zeros(3, N, dtype=torch.float32)
        obs[0, a] = 1.0
        obs[1, b] = 1.0
        obs[2, c] = 1.0

        metadata = {
            "a": int(a),
            "b": int(b),
            "c": int(c),
            "d": int(d),
            "rule": self.RULES[rule_idx],
            "rule_idx": int(rule_idx),
            "alphabet_size": N,
            "shift_k": k,
        }
        return obs, int(d), metadata


# ---------------------------------------------------------------------------
# InductionRuleAdapter
# ---------------------------------------------------------------------------


class InductionRuleAdapter(_BaseSyntheticAdapter):
    """Classify which built-in rule produced a small set of (x, f(x)) pairs.

    Six rules over an integer alphabet of size ``alphabet_size``:

    0. identity        f(x) = x
    1. successor       f(x) = (x + 1) mod N
    2. predecessor     f(x) = (x - 1) mod N
    3. double_mod      f(x) = (2 * x) mod N
    4. flip            f(x) = (N - 1 - x) mod N
    5. shift_by_k      f(x) = (x + k) mod N, k drawn from {3, 4, 5}

    Observation: float tensor of shape ``[num_examples * 2, alphabet_size]``.
    Each example contributes two rows: a one-hot of ``x`` followed by a
    one-hot of ``f(x)``.

    Target: integer in ``[0, 6)`` — the rule index.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}
    RULES = (
        "identity",
        "successor",
        "predecessor",
        "double_mod",
        "flip",
        "shift_by_k",
    )

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_examples", 4)
        cfg.setdefault("alphabet_size", 12)
        if int(cfg["num_examples"]) < 1:
            raise ValueError("generator.num_examples must be at least 1")
        if int(cfg["alphabet_size"]) < 4:
            raise ValueError("generator.alphabet_size must be at least 4")
        return cfg

    @staticmethod
    def _apply_rule(rule_idx: int, x: int, N: int, k: int) -> int:
        if rule_idx == 0:
            return x
        if rule_idx == 1:
            return (x + 1) % N
        if rule_idx == 2:
            return (x - 1) % N
        if rule_idx == 3:
            return (2 * x) % N
        if rule_idx == 4:
            return (N - 1 - x) % N
        if rule_idx == 5:
            return (x + k) % N
        raise ValueError(f"unknown rule index {rule_idx}")

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        num_ex = int(cfg["num_examples"])
        N = int(cfg["alphabet_size"])
        num_rules = len(self.RULES)

        rule_idx = _randint(rng, 0, num_rules)
        k_options = [opt for opt in (3, 4, 5) if opt < N]
        if not k_options:
            k_options = [1]
        k = k_options[_randint(rng, 0, len(k_options))]

        rows: list[torch.Tensor] = []
        examples: list[tuple[int, int]] = []
        for _ in range(num_ex):
            x = _randint(rng, 0, N)
            y = self._apply_rule(rule_idx, x, N, k)
            input_row = torch.zeros(N, dtype=torch.float32)
            input_row[x] = 1.0
            output_row = torch.zeros(N, dtype=torch.float32)
            output_row[y] = 1.0
            rows.append(input_row)
            rows.append(output_row)
            examples.append((int(x), int(y)))

        obs = torch.stack(rows, dim=0)

        metadata = {
            "num_examples": num_ex,
            "alphabet_size": N,
            "rule": self.RULES[rule_idx],
            "rule_idx": int(rule_idx),
            "shift_k": int(k) if rule_idx == 5 else None,
            "examples": examples,
        }
        return obs, int(rule_idx), metadata


# ---------------------------------------------------------------------------
# MinimumEvidenceAdapter
# ---------------------------------------------------------------------------


class MinimumEvidenceAdapter(_BaseSyntheticAdapter):
    """Predict the changepoint index in a noisy bit sequence.

    The sequence has a hidden binary class ``c``. Bits before the changepoint
    ``k`` are uniform; bits at and after ``k`` are biased toward ``c`` with
    probability ``signal_strength``. The model must locate ``k`` from the
    sequence alone — neither ``c`` nor ``k`` appear in the observation.

    Observation: float tensor of shape ``[sequence_length]`` with entries in
    ``{0.0, 1.0}``.

    Target: integer in ``[1, sequence_length)`` — the changepoint index.
    Index 0 is excluded so every sample has at least one pre-change bit.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("sequence_length", 16)
        cfg.setdefault("signal_strength", 0.85)
        L = int(cfg["sequence_length"])
        if L < 4:
            raise ValueError("generator.sequence_length must be at least 4")
        ss = float(cfg["signal_strength"])
        if not 0.5 < ss <= 1.0:
            raise ValueError("generator.signal_strength must be in (0.5, 1.0]")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        L = int(cfg["sequence_length"])
        ss = float(cfg["signal_strength"])

        c = _randint(rng, 0, 2)
        # k in [1, L) so there is always at least one pre-change bit.
        k = _randint(rng, 1, L)

        bits = torch.zeros(L, dtype=torch.float32)
        for i in range(k):
            bits[i] = float(_randint(rng, 0, 2))
        for i in range(k, L):
            u = _randint(rng, 0, 1 << 20) / float(1 << 20)
            target_bit = c if u < ss else 1 - c
            bits[i] = float(target_bit)

        metadata = {
            "true_class": int(c),
            "changepoint": int(k),
            "sequence_length": L,
            "signal_strength": ss,
        }
        return bits, int(k), metadata


# ---------------------------------------------------------------------------
# FlagInconsistentExamplesAdapter
# ---------------------------------------------------------------------------


class FlagInconsistentExamplesAdapter(_BaseSyntheticAdapter):
    """Identify which (x, y) pair in a sequence violates the stated rule.

    The model receives a rule indicator plus ``num_examples`` (x, y) pairs.
    All pairs except one are consistent with the rule; that one has a
    corrupted ``y`` chosen uniformly from the alphabet minus the correct
    answer. The task is to point at the corrupted index.

    Observation: float tensor of shape ``[1 + 2 * num_examples, alphabet_size]``.
    Row 0 one-hot encodes the rule index (in the first ``len(RULES)``
    positions of the alphabet axis; the rest are zeros). Subsequent rows
    alternate one-hot ``x`` and one-hot ``y``.

    Target: integer in ``[0, num_examples)`` — the index of the corrupted
    pair.

    Rule family (identical structure to InductionRuleAdapter so the two
    nodes can share notation; the ``shift_by_k`` slot here is fixed to
    ``k = 3`` so the rule is fully specified by the rule index alone):

    0. identity        f(x) = x
    1. successor       f(x) = (x + 1) mod N
    2. predecessor     f(x) = (x - 1) mod N
    3. double_mod      f(x) = (2 * x) mod N
    4. flip            f(x) = (N - 1 - x) mod N
    5. shift_by_3      f(x) = (x + 3) mod N
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}
    RULES = (
        "identity",
        "successor",
        "predecessor",
        "double_mod",
        "flip",
        "shift_by_3",
    )

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_examples", 4)
        cfg.setdefault("alphabet_size", 12)
        num_ex = int(cfg["num_examples"])
        N = int(cfg["alphabet_size"])
        if num_ex < 2:
            raise ValueError("generator.num_examples must be at least 2")
        if N < len(self.RULES):
            raise ValueError(
                f"generator.alphabet_size must be at least {len(self.RULES)} so the "
                "rule one-hot fits in the alphabet axis"
            )
        return cfg

    @staticmethod
    def _apply_rule(rule_idx: int, x: int, N: int) -> int:
        if rule_idx == 0:
            return x
        if rule_idx == 1:
            return (x + 1) % N
        if rule_idx == 2:
            return (x - 1) % N
        if rule_idx == 3:
            return (2 * x) % N
        if rule_idx == 4:
            return (N - 1 - x) % N
        if rule_idx == 5:
            return (x + 3) % N
        raise ValueError(f"unknown rule index {rule_idx}")

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        num_ex = int(cfg["num_examples"])
        N = int(cfg["alphabet_size"])
        num_rules = len(self.RULES)

        rule_idx = _randint(rng, 0, num_rules)
        corrupt_idx = _randint(rng, 0, num_ex)

        rule_row = torch.zeros(N, dtype=torch.float32)
        rule_row[rule_idx] = 1.0
        rows = [rule_row]
        examples: list[dict] = []
        for i in range(num_ex):
            x = _randint(rng, 0, N)
            y_correct = self._apply_rule(rule_idx, x, N)
            if i == corrupt_idx:
                # Draw a y_corrupted != y_correct. With N >= num_rules >= 6
                # the rejection loop is bounded by N tries in the worst case.
                while True:
                    y = _randint(rng, 0, N)
                    if y != y_correct:
                        break
            else:
                y = y_correct
            x_row = torch.zeros(N, dtype=torch.float32)
            x_row[x] = 1.0
            y_row = torch.zeros(N, dtype=torch.float32)
            y_row[y] = 1.0
            rows.append(x_row)
            rows.append(y_row)
            examples.append(
                {"x": int(x), "y": int(y), "y_correct": int(y_correct)}
            )

        obs = torch.stack(rows, dim=0)
        metadata = {
            "rule_idx": int(rule_idx),
            "rule": self.RULES[rule_idx],
            "corrupt_idx": int(corrupt_idx),
            "examples": examples,
            "num_examples": num_ex,
            "alphabet_size": N,
        }
        return obs, int(corrupt_idx), metadata


# ---------------------------------------------------------------------------
# BudgetAwareClassificationAdapter
# ---------------------------------------------------------------------------


class BudgetAwareClassificationAdapter(_BaseSyntheticAdapter):
    """Classify a noisy class signal where the per-sample noise level (and
    the allowed tolerance for credit) is determined by an explicit budget
    channel.

    Generator:

    1. Draw budget ``b`` uniformly from ``[0, len(noise_levels))``.
    2. Draw true class ``c`` uniformly from ``[0, num_classes)``.
    3. Build features = ``one_hot(c) + Normal(0, noise_levels[b])``.
    4. Append a one-hot encoding of ``b`` so the model can read the budget.

    The training target is ``c`` exactly; the score is graded by the
    ``accuracy_in_valid_set`` metric using the budget-dependent
    ``valid_set`` recorded in metadata: predictions within ``tolerances[b]``
    of ``c`` (modulo ``num_classes``) count as correct.

    Observation: float tensor of shape ``[num_classes + len(noise_levels)]``.

    Target: integer in ``[0, num_classes)``.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_classes", 16)
        cfg.setdefault("noise_levels", [1.0, 0.3, 0.05])
        cfg.setdefault("tolerances", [2, 1, 0])
        K = int(cfg["num_classes"])
        nl = [float(v) for v in cfg["noise_levels"]]
        tols = [int(v) for v in cfg["tolerances"]]
        if K < 4:
            raise ValueError("generator.num_classes must be at least 4")
        if len(nl) != len(tols):
            raise ValueError(
                "generator.noise_levels and generator.tolerances must have the same length"
            )
        if any(v < 0 for v in nl):
            raise ValueError("generator.noise_levels entries must be non-negative")
        if any(v < 0 for v in tols):
            raise ValueError("generator.tolerances entries must be non-negative")
        if any(2 * t + 1 > K for t in tols):
            raise ValueError(
                "each tolerance must satisfy 2 * tolerance + 1 <= num_classes so "
                "the valid_set is a proper subset"
            )
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        K = int(cfg["num_classes"])
        nl = [float(v) for v in cfg["noise_levels"]]
        tols = [int(v) for v in cfg["tolerances"]]
        num_budgets = len(nl)

        b = _randint(rng, 0, num_budgets)
        c = _randint(rng, 0, K)

        features = torch.zeros(K, dtype=torch.float32)
        features[c] = 1.0
        noise = torch.randn(K, generator=rng) * nl[b]
        features = features + noise

        budget_channel = torch.zeros(num_budgets, dtype=torch.float32)
        budget_channel[b] = 1.0
        observation = torch.cat([features, budget_channel], dim=0)

        tol = tols[b]
        valid_set = sorted({(c + d) % K for d in range(-tol, tol + 1)})
        metadata = {
            "true_class": int(c),
            "budget": int(b),
            "noise_std": nl[b],
            "tolerance": tol,
            "valid_set": [int(v) for v in valid_set],
        }
        return observation, int(c), metadata


# ---------------------------------------------------------------------------
# ConsistencyUnderPermutationAdapter
# ---------------------------------------------------------------------------


class ConsistencyUnderPermutationAdapter(_BaseSyntheticAdapter):
    """Predict a permutation-invariant class; pairs are scored on
    ``consistency × accuracy``.

    Each *pair* of consecutive sample indices shares a hidden class ``c``
    and a permutation index ``p``. Even-indexed samples encode the
    "canonical" view of ``c``; odd-indexed samples encode the same class
    after applying permutation ``p`` to the feature layout. Both samples
    carry the same target ``c``, so a model that has learned the
    permutation invariance produces identical predictions for both pair
    members.

    Observation: float tensor of shape ``[feature_dim]``. The feature axis
    is partitioned into ``num_classes`` blocks of ``slots_per_class`` slots.
    The canonical view activates slot 0 of class ``c``'s block; the
    permuted view activates slot ``p`` of the same block, plus a small
    Gaussian noise everywhere.

    Target: integer in ``[0, num_classes)``.

    Pair structure is exposed via ``metadata["pair_id"]`` and is consumed
    by the ``consistency_under_pairing`` metric. The synthetic adapter
    emits pairs at consecutive indices ``2k`` and ``2k + 1``; combined
    with the evaluator's ``shuffle=False`` val/test path, this keeps pair
    members in the same batch order so the metric can group them.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_classes", 4)
        cfg.setdefault("slots_per_class", 4)
        cfg.setdefault("noise_std", 0.1)
        K = int(cfg["num_classes"])
        P = int(cfg["slots_per_class"])
        if K < 2 or P < 2:
            raise ValueError(
                "generator.num_classes and generator.slots_per_class must both be >= 2"
            )
        if float(cfg["noise_std"]) < 0:
            raise ValueError("generator.noise_std must be >= 0")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        K = int(cfg["num_classes"])
        P = int(cfg["slots_per_class"])
        noise_std = float(cfg["noise_std"])
        feature_dim = K * P

        pair_id = index // 2
        role_idx = index % 2  # 0 = canonical, 1 = permuted

        # Pair RNG seeded by the pair's anchor index so both members share
        # the same class and permutation draw.
        pair_rng = _sample_rng(self.seed, split, pair_id * 2)
        c = _randint(pair_rng, 0, K)
        # Permutation index in [1, P): zero would make the permuted view
        # identical to the canonical view, which would let a degenerate
        # "always predict from slot 0" model look consistent for free.
        p_idx = _randint(pair_rng, 1, P)

        base = torch.zeros(feature_dim, dtype=torch.float32)
        if role_idx == 0:
            slot = c * P + 0
            role = "canonical"
        else:
            slot = c * P + p_idx
            role = "permuted"
        base[slot] = 1.0

        noise = torch.randn(feature_dim, generator=rng) * noise_std
        observation = base + noise

        metadata = {
            "pair_id": int(pair_id),
            "role": role,
            "true_class": int(c),
            "perm_idx": int(p_idx),
            "slots_per_class": P,
            "feature_dim": feature_dim,
        }
        return observation, int(c), metadata


# ---------------------------------------------------------------------------
# SubitizingAdapter
# ---------------------------------------------------------------------------


class SubitizingAdapter(_BaseSyntheticAdapter):
    """See-N-at-a-glance count of dots on a small 2D grid.

    Observation: float tensor of shape ``[grid_h, grid_w]`` carrying ``n``
    dots at distinct integer cells (value 1.0) plus low-amplitude Gaussian
    noise with standard deviation ``noise_std``.

    Target: integer in ``[0, max_count]`` — the dot count ``n``.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("grid_h", 8)
        cfg.setdefault("grid_w", 8)
        cfg.setdefault("max_count", 10)
        cfg.setdefault("noise_std", 0.05)
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        M = int(cfg["max_count"])
        if H < 2 or W < 2:
            raise ValueError("generator.grid_h and grid_w must each be >= 2")
        if M < 1:
            raise ValueError("generator.max_count must be >= 1")
        if M > H * W:
            raise ValueError(
                "generator.max_count must be <= grid_h * grid_w so all dots "
                "fit in distinct cells"
            )
        if float(cfg["noise_std"]) < 0:
            raise ValueError("generator.noise_std must be >= 0")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        M = int(cfg["max_count"])
        noise_std = float(cfg["noise_std"])

        n = _randint(rng, 0, M + 1)
        total_cells = H * W
        perm = torch.randperm(total_cells, generator=rng)
        chosen = perm[:n] if n > 0 else perm[:0]

        grid = torch.zeros(H, W, dtype=torch.float32)
        for cell in chosen.tolist():
            r = int(cell) // W
            c = int(cell) % W
            grid[r, c] = 1.0
        if noise_std > 0:
            grid = grid + torch.randn(H, W, generator=rng) * noise_std

        metadata = {
            "count": int(n),
            "max_count": M,
            "grid_h": H,
            "grid_w": W,
            "noise_std": noise_std,
            "dot_cells": [int(x) for x in chosen.tolist()],
        }
        return grid, int(n), metadata


# ---------------------------------------------------------------------------
# OrdinalVsCardinalAdapter
# ---------------------------------------------------------------------------


class OrdinalVsCardinalAdapter(_BaseSyntheticAdapter):
    """Distinguish "the 5th item" from "5 items".

    Observation: float tensor of shape ``[2 + sequence_length, vocab_size]``.
    Row 0 one-hot encodes the mode flag (slot 0 = cardinal, slot 1 = ordinal;
    remaining slots zero). Row 1 one-hot encodes the query position (used
    only in ordinal mode). Rows ``2..`` are one-hot tokens in
    ``[0, vocab_size)``.

    Target: integer label drawn from the combined target space
    ``[0, max(vocab_size, sequence_length + 1))``.

    - Cardinal mode: the count of the chosen "target token" in the
      sequence, in ``[0, sequence_length]``.
    - Ordinal mode: the token at the query position, in
      ``[0, vocab_size)``.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("sequence_length", 6)
        cfg.setdefault("vocab_size", 8)
        cfg.setdefault("max_count", 6)
        L = int(cfg["sequence_length"])
        V = int(cfg["vocab_size"])
        if L < 2:
            raise ValueError("generator.sequence_length must be >= 2")
        if V < 2:
            raise ValueError("generator.vocab_size must be >= 2")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        L = int(cfg["sequence_length"])
        V = int(cfg["vocab_size"])

        mode = _randint(rng, 0, 2)  # 0 = cardinal, 1 = ordinal
        target_token = _randint(rng, 0, V)
        query_pos = _randint(rng, 0, L)
        total_classes = max(V, L + 1)

        # Generate the sequence. For cardinal mode, we want a balanced count
        # of the target token: pick a count uniformly in [0, L], then place.
        # For ordinal mode, draw uniformly so the token at the queried
        # position is roughly uniform over the vocab.
        sequence = torch.zeros(L, dtype=torch.int64)
        if mode == 0:
            count = _randint(rng, 0, L + 1)
            positions = torch.randperm(L, generator=rng)[:count].tolist()
            position_set = set(int(p) for p in positions)
            for i in range(L):
                if i in position_set:
                    sequence[i] = target_token
                else:
                    # Draw any token other than target_token to keep the
                    # count exact.
                    while True:
                        t = _randint(rng, 0, V)
                        if t != target_token or V == 1:
                            sequence[i] = t
                            break
            target_label = int(count)
        else:
            for i in range(L):
                sequence[i] = _randint(rng, 0, V)
            target_label = int(sequence[query_pos].item())

        obs = torch.zeros(2 + L, V, dtype=torch.float32)
        obs[0, mode] = 1.0
        obs[1, query_pos] = 1.0
        for i in range(L):
            obs[2 + i, int(sequence[i].item())] = 1.0

        metadata = {
            "mode": "cardinal" if mode == 0 else "ordinal",
            "mode_idx": int(mode),
            "target_token": int(target_token),
            "query_pos": int(query_pos),
            "sequence": [int(t) for t in sequence.tolist()],
            "sequence_length": L,
            "vocab_size": V,
            "total_classes": int(total_classes),
        }
        return obs, int(target_label), metadata


# ---------------------------------------------------------------------------
# ModeContextRoutingAdapter
# ---------------------------------------------------------------------------


class ModeContextRoutingAdapter(_BaseSyntheticAdapter):
    """Identify whether a sequence query asks for cardinal or ordinal reading.

    This is a scaffold for ``quantity.ordinal_vs_cardinal.v1``. It uses the
    same observation contract, but the target is only the mode bit:

    * ``0``: cardinal context, interpret the sequence as "how many".
    * ``1``: ordinal context, interpret the sequence as "which item".

    The task is deliberately simple. Its purpose is to teach a shared trunk to
    preserve the context row before the harder node asks the model to apply the
    selected rule.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("sequence_length", 6)
        cfg.setdefault("vocab_size", 8)
        L = int(cfg["sequence_length"])
        V = int(cfg["vocab_size"])
        if L < 2:
            raise ValueError("generator.sequence_length must be >= 2")
        if V < 2:
            raise ValueError("generator.vocab_size must be >= 2")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        L = int(cfg["sequence_length"])
        V = int(cfg["vocab_size"])

        mode = _randint(rng, 0, 2)
        target_token = _randint(rng, 0, V)
        query_pos = _randint(rng, 0, L)
        sequence = torch.randint(0, V, (L,), generator=rng, dtype=torch.int64)

        obs = torch.zeros(2 + L, V, dtype=torch.float32)
        obs[0, mode] = 1.0
        obs[1, query_pos] = 1.0
        for i in range(L):
            obs[2 + i, int(sequence[i].item())] = 1.0

        metadata = {
            "mode": "cardinal" if mode == 0 else "ordinal",
            "mode_idx": int(mode),
            "target_token": int(target_token),
            "query_pos": int(query_pos),
            "sequence": [int(t) for t in sequence.tolist()],
            "sequence_length": L,
            "vocab_size": V,
        }
        return obs, int(mode), metadata


# ---------------------------------------------------------------------------
# MagnitudeEstimationAdapter
# ---------------------------------------------------------------------------


class MagnitudeEstimationAdapter(_BaseSyntheticAdapter):
    """Order-of-magnitude bucket classification of a quantity encoded in a
    non-decimal base.

    Observation: float tensor of shape ``[encoding_dim]``. The first
    ``num_digits`` entries carry the digits of the quantity in
    ``encoding_base`` (each digit normalised to ``[0, 1]`` via division by
    ``encoding_base - 1``). The remaining entries are low-amplitude noise.

    Target: bucket index in ``[0, num_buckets)``. Bucket ``i`` covers the
    log10 range ``[i, i + 1)``.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_buckets", 6)
        cfg.setdefault("encoding_dim", 32)
        cfg.setdefault("encoding_base", 7)
        cfg.setdefault("noise_std", 0.05)
        B = int(cfg["num_buckets"])
        D = int(cfg["encoding_dim"])
        base = int(cfg["encoding_base"])
        if B < 2:
            raise ValueError("generator.num_buckets must be >= 2")
        if base < 2:
            raise ValueError("generator.encoding_base must be >= 2")
        # Need enough digits to represent the largest bucket value.
        max_value = 10 ** B - 1
        required_digits = 1
        v = max_value
        while v >= base:
            v //= base
            required_digits += 1
        if D < required_digits:
            raise ValueError(
                f"generator.encoding_dim ({D}) must be >= {required_digits} "
                f"to encode the largest value in base {base}"
            )
        if float(cfg["noise_std"]) < 0:
            raise ValueError("generator.noise_std must be >= 0")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        B = int(cfg["num_buckets"])
        D = int(cfg["encoding_dim"])
        base = int(cfg["encoding_base"])
        noise_std = float(cfg["noise_std"])

        bucket = _randint(rng, 0, B)
        # Bucket b covers log10 range [b, b+1): values in [10**b, 10**(b+1)).
        lo = 10 ** bucket
        hi = 10 ** (bucket + 1)
        value = _randint(rng, lo, hi)

        # Encode value in the requested base.
        digits: list[int] = []
        v = value
        while v > 0 or not digits:
            digits.append(v % base)
            v //= base
        # Pad with zeros up to the required width; truncate excess
        # high-order zeros if needed. ``digits`` is little-endian.
        encoded = torch.zeros(D, dtype=torch.float32)
        for i, d in enumerate(digits):
            if i >= D:
                break
            encoded[i] = float(d) / float(base - 1)

        if noise_std > 0:
            encoded = encoded + torch.randn(D, generator=rng) * noise_std

        metadata = {
            "value": int(value),
            "bucket": int(bucket),
            "num_buckets": B,
            "encoding_base": base,
            "digits": digits,
            "noise_std": noise_std,
        }
        return encoded, int(bucket), metadata


# ---------------------------------------------------------------------------
# ProportionAdapter
# ---------------------------------------------------------------------------


class ProportionAdapter(_BaseSyntheticAdapter):
    """Classify the proportion (part / whole) into one of ``num_buckets``
    contiguous buckets.

    Observation: float tensor of shape ``[2, vector_length]`` — two stacked
    binary vectors. Row 0 is the "part" (a subset of indices); row 1 is
    the "whole" (a superset that includes every 1 in the part).

    Target: bucket index in ``[0, num_buckets)``. Bucket ``b`` covers the
    half-open ratio range ``[b / num_buckets, (b + 1) / num_buckets)`` for
    ``b < num_buckets - 1``; the last bucket is closed on the right and
    includes ratio 1.0.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("vector_length", 16)
        cfg.setdefault("num_buckets", 5)
        L = int(cfg["vector_length"])
        B = int(cfg["num_buckets"])
        if B < 2:
            raise ValueError("generator.num_buckets must be >= 2")
        if L < B:
            raise ValueError(
                "generator.vector_length must be >= num_buckets so each "
                "bucket has at least one reachable part count"
            )
        return cfg

    @staticmethod
    def _bucket_part_range(bucket: int, num_buckets: int, whole: int) -> tuple[int, int]:
        """Return inclusive (lo_part, hi_part) such that part/whole falls in
        bucket ``b`` under the half-open convention (closed on the right
        for the final bucket)."""
        import math as _math

        lo_part = int(_math.ceil(bucket * whole / num_buckets))
        if bucket == num_buckets - 1:
            hi_part = whole
        else:
            hi_part = int(_math.ceil((bucket + 1) * whole / num_buckets)) - 1
        if hi_part < lo_part:
            hi_part = lo_part
        return lo_part, hi_part

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        L = int(cfg["vector_length"])
        B = int(cfg["num_buckets"])

        bucket = _randint(rng, 0, B)
        whole_size = _randint(rng, B, L + 1)
        lo, hi = self._bucket_part_range(bucket, B, whole_size)
        part_size = _randint(rng, lo, hi + 1)

        perm = torch.randperm(L, generator=rng)
        whole_indices = perm[:whole_size].tolist()
        part_indices = whole_indices[:part_size]

        part_vec = torch.zeros(L, dtype=torch.float32)
        whole_vec = torch.zeros(L, dtype=torch.float32)
        for i in part_indices:
            part_vec[int(i)] = 1.0
        for i in whole_indices:
            whole_vec[int(i)] = 1.0

        observation = torch.stack([part_vec, whole_vec], dim=0)
        metadata = {
            "bucket": int(bucket),
            "part_size": int(part_size),
            "whole_size": int(whole_size),
            "ratio": part_size / whole_size,
            "vector_length": L,
            "num_buckets": B,
        }
        return observation, int(bucket), metadata


# ---------------------------------------------------------------------------
# MentalRotationAdapter
# ---------------------------------------------------------------------------


class MentalRotationAdapter(_BaseSyntheticAdapter):
    """Shepard-Metzler-style mental rotation: decide whether the second
    shape is a rotation or a mirror of the first.

    Observation: float tensor of shape ``[2, grid_h, grid_w]``. Each grid
    holds a small connected blob of ``num_cubes`` cells (value 1.0).

    Target: ``0`` (rotation) or ``1`` (mirror).
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("grid_h", 12)
        cfg.setdefault("grid_w", 12)
        cfg.setdefault("num_cubes", 4)
        cfg.setdefault("angles", [90, 180, 270])
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        N = int(cfg["num_cubes"])
        if H < 4 or W < 4:
            raise ValueError("generator.grid_h and grid_w must be >= 4")
        if N < 2:
            raise ValueError("generator.num_cubes must be >= 2")
        if N > H * W // 4:
            raise ValueError(
                "generator.num_cubes too large for the grid; keep "
                "num_cubes <= (grid_h * grid_w) / 4 so rotations fit"
            )
        angles = [int(a) for a in cfg["angles"]]
        for a in angles:
            if a not in (90, 180, 270):
                raise ValueError("generator.angles entries must be in {90, 180, 270}")
        if not angles:
            raise ValueError("generator.angles must not be empty")
        return cfg

    @staticmethod
    def _grow_blob(rng: torch.Generator, H: int, W: int, n: int) -> list[tuple[int, int]]:
        # Random walk from a centre cell, expand by stepping to a random
        # neighbour until we have n distinct cells.
        cells: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        start = (_randint(rng, 0, H), _randint(rng, 0, W))
        cells.append(start)
        seen.add(start)
        while len(cells) < n:
            anchor = cells[_randint(rng, 0, len(cells))]
            r, c = anchor
            neighbours = [
                (r - 1, c),
                (r + 1, c),
                (r, c - 1),
                (r, c + 1),
            ]
            valid = [
                (nr, nc)
                for nr, nc in neighbours
                if 0 <= nr < H and 0 <= nc < W and (nr, nc) not in seen
            ]
            if not valid:
                # Fall back: pick any cell on the grid not yet used.
                free = [
                    (r2, c2)
                    for r2 in range(H)
                    for c2 in range(W)
                    if (r2, c2) not in seen
                ]
                if not free:
                    break
                pick = free[_randint(rng, 0, len(free))]
            else:
                pick = valid[_randint(rng, 0, len(valid))]
            cells.append(pick)
            seen.add(pick)
        return cells

    @staticmethod
    def _rotate(cells: list[tuple[int, int]], angle: int, H: int, W: int) -> list[tuple[int, int]]:
        rotated: list[tuple[int, int]] = []
        for r, c in cells:
            if angle == 90:
                nr, nc = c, H - 1 - r
            elif angle == 180:
                nr, nc = H - 1 - r, W - 1 - c
            elif angle == 270:
                nr, nc = W - 1 - c, r
            else:
                nr, nc = r, c
            rotated.append((nr, nc))
        # Translate back into the grid if rotation pushed cells out.
        min_r = min(r for r, _ in rotated)
        min_c = min(c for _, c in rotated)
        max_r = max(r for r, _ in rotated)
        max_c = max(c for _, c in rotated)
        # Shift to non-negative and within bounds.
        shift_r = -min_r if min_r < 0 else 0
        shift_c = -min_c if min_c < 0 else 0
        rotated = [(r + shift_r, c + shift_c) for r, c in rotated]
        max_r += shift_r
        max_c += shift_c
        if max_r >= H:
            rotated = [(r - (max_r - H + 1), c) for r, c in rotated]
        if max_c >= W:
            rotated = [(r, c - (max_c - W + 1)) for r, c in rotated]
        return rotated

    @staticmethod
    def _mirror(cells: list[tuple[int, int]], W: int) -> list[tuple[int, int]]:
        return [(r, W - 1 - c) for r, c in cells]

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        N = int(cfg["num_cubes"])
        angles = [int(a) for a in cfg["angles"]]

        cells = self._grow_blob(rng, H, W, N)
        is_mirror = _randint(rng, 0, 2)
        angle = angles[_randint(rng, 0, len(angles))]

        rotated = self._rotate(cells, angle, H, W)
        if is_mirror == 1:
            transformed = self._mirror(rotated, W)
        else:
            transformed = rotated

        grid_a = torch.zeros(H, W, dtype=torch.float32)
        grid_b = torch.zeros(H, W, dtype=torch.float32)
        for r, c in cells:
            grid_a[r, c] = 1.0
        for r, c in transformed:
            grid_b[r, c] = 1.0

        observation = torch.stack([grid_a, grid_b], dim=0)
        metadata = {
            "is_mirror": int(is_mirror),
            "angle": int(angle),
            "num_cubes": N,
            "grid_h": H,
            "grid_w": W,
            "cells_a": [[int(r), int(c)] for r, c in cells],
            "cells_b": [[int(r), int(c)] for r, c in transformed],
        }
        return observation, int(is_mirror), metadata


# ---------------------------------------------------------------------------
# PerspectiveTakingAdapter
# ---------------------------------------------------------------------------


class PerspectiveTakingAdapter(_BaseSyntheticAdapter):
    """Level-1 visibility: does the agent see the query object?

    Observation: float tensor of shape
    ``[grid_h, grid_w, num_object_types + 2]``. The first
    ``num_object_types`` channels mark objects of each type at their cells.
    Channel ``num_object_types`` marks the agent's position; the final
    channel marks the queried target cell.

    Target: ``0`` (not visible) or ``1`` (visible) — visibility is
    geometric: the target cell lies inside a rectangular frustum of depth
    ``frustum_depth`` and half-width ``frustum_width`` extending from the
    agent in its facing direction.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("grid_h", 8)
        cfg.setdefault("grid_w", 8)
        cfg.setdefault("num_objects", 4)
        cfg.setdefault("num_object_types", 3)
        cfg.setdefault("frustum_depth", 3)
        cfg.setdefault("frustum_width", 1)
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        if H < 4 or W < 4:
            raise ValueError("generator.grid_h and grid_w must be >= 4")
        if int(cfg["num_objects"]) < 1:
            raise ValueError("generator.num_objects must be >= 1")
        if int(cfg["num_object_types"]) < 1:
            raise ValueError("generator.num_object_types must be >= 1")
        if int(cfg["frustum_depth"]) < 1:
            raise ValueError("generator.frustum_depth must be >= 1")
        if int(cfg["frustum_width"]) < 0:
            raise ValueError("generator.frustum_width must be >= 0")
        return cfg

    @staticmethod
    def _in_frustum(
        agent: tuple[int, int],
        facing: int,
        target: tuple[int, int],
        depth: int,
        width: int,
    ) -> bool:
        ar, ac = agent
        tr, tc = target
        dr = tr - ar
        dc = tc - ac
        # Facing: 0 = north (-r), 1 = east (+c), 2 = south (+r), 3 = west (-c).
        if facing == 0:
            forward = -dr
            side = dc
        elif facing == 1:
            forward = dc
            side = dr
        elif facing == 2:
            forward = dr
            side = -dc
        else:
            forward = -dc
            side = -dr
        return 1 <= forward <= depth and abs(side) <= width

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        num_objects = int(cfg["num_objects"])
        num_types = int(cfg["num_object_types"])
        depth = int(cfg["frustum_depth"])
        width = int(cfg["frustum_width"])
        channels = num_types + 2

        # Place agent.
        agent = (_randint(rng, 0, H), _randint(rng, 0, W))
        facing = _randint(rng, 0, 4)

        # Place objects at distinct cells != agent.
        total_cells = H * W
        perm = torch.randperm(total_cells, generator=rng).tolist()
        objects: list[tuple[int, int, int]] = []  # (r, c, type)
        for p in perm:
            r = int(p) // W
            c = int(p) % W
            if (r, c) == agent:
                continue
            t = _randint(rng, 0, num_types)
            objects.append((r, c, t))
            if len(objects) >= num_objects:
                break

        # Force class balance: sample target label first, then choose the
        # query cell to match.
        target_label = _randint(rng, 0, 2)
        # Build sets of cells inside / outside the frustum.
        in_cells: list[tuple[int, int]] = []
        out_cells: list[tuple[int, int]] = []
        for r in range(H):
            for c in range(W):
                if (r, c) == agent:
                    continue
                if self._in_frustum(agent, facing, (r, c), depth, width):
                    in_cells.append((r, c))
                else:
                    out_cells.append((r, c))
        if target_label == 1 and not in_cells:
            target_label = 0
        elif target_label == 0 and not out_cells:
            target_label = 1
        choices = in_cells if target_label == 1 else out_cells
        query_cell = choices[_randint(rng, 0, len(choices))]

        obs = torch.zeros(H, W, channels, dtype=torch.float32)
        for r, c, t in objects:
            obs[r, c, t] = 1.0
        ar, ac = agent
        obs[ar, ac, num_types] = 1.0
        qr, qc = query_cell
        obs[qr, qc, num_types + 1] = 1.0

        metadata = {
            "agent_pos": [int(ar), int(ac)],
            "facing": int(facing),
            "query_pos": [int(qr), int(qc)],
            "visible": int(target_label),
            "objects": [[int(r), int(c), int(t)] for r, c, t in objects],
            "frustum_depth": depth,
            "frustum_width": width,
            "grid_h": H,
            "grid_w": W,
        }
        return obs, int(target_label), metadata


# ---------------------------------------------------------------------------
# BongardAnalogyAdapter
# ---------------------------------------------------------------------------


class BongardAnalogyAdapter(_BaseSyntheticAdapter):
    """Bongard-style rule classification: 6 positive + 6 negative examples
    plus a single query pattern.

    Observation: float tensor of shape ``[13, grid_h, grid_w]``. Rows 0-5
    are positive examples; rows 6-11 are negative examples; row 12 is the
    query pattern.

    Target: ``0`` if the query belongs to the positive class, ``1``
    otherwise.

    Rule families:

    - ``parity``: positive = even cell count; negative = odd count.
    - ``count``: positive = cell count >= threshold; negative < threshold.
    - ``topology``: positive = single connected component; negative = >= 2
      components.
    - ``spatial``: positive = centre of mass in the upper half; negative =
      lower half.
    """

    DEFAULT_SIZES = {"train": 2048, "val": 512, "test": 512}
    RULE_FAMILIES = ("parity", "count", "topology", "spatial")

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("grid_h", 8)
        cfg.setdefault("grid_w", 8)
        cfg.setdefault("rule_families", list(self.RULE_FAMILIES))
        cfg.setdefault("min_cells", 2)
        cfg.setdefault("max_cells", 10)
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        if H < 4 or W < 4:
            raise ValueError("generator.grid_h and grid_w must be >= 4")
        families = list(cfg["rule_families"])
        for f in families:
            if f not in self.RULE_FAMILIES:
                raise ValueError(
                    f"unknown rule family {f!r}; expected one of {self.RULE_FAMILIES}"
                )
        if not families:
            raise ValueError("generator.rule_families must not be empty")
        if int(cfg["min_cells"]) < 1:
            raise ValueError("generator.min_cells must be >= 1")
        if int(cfg["max_cells"]) < int(cfg["min_cells"]) + 2:
            raise ValueError(
                "generator.max_cells must exceed min_cells by at least 2 so "
                "the count rule has slack on both sides"
            )
        return cfg

    @staticmethod
    def _sample_pattern(
        rng: torch.Generator, H: int, W: int, n_cells: int, connected: bool
    ) -> list[tuple[int, int]]:
        if connected:
            return MentalRotationAdapter._grow_blob(rng, H, W, n_cells)
        # Build a disconnected pattern: place cells uniformly at random and
        # verify the result is disconnected; otherwise retry.
        for _ in range(8):
            perm = torch.randperm(H * W, generator=rng)[:n_cells].tolist()
            cells = [(int(p) // W, int(p) % W) for p in perm]
            if not _is_connected(cells):
                return cells
        # Fallback: split a connected blob into two patches.
        blob = MentalRotationAdapter._grow_blob(rng, H, W, n_cells)
        if len(blob) < 2:
            return blob
        return [blob[0], (H - 1 - blob[0][0], W - 1 - blob[0][1])]

    def _emit_pattern(
        self,
        rng: torch.Generator,
        rule: str,
        side: int,  # 0 = positive, 1 = negative
        cfg: dict,
    ) -> tuple[torch.Tensor, dict]:
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        lo = int(cfg["min_cells"])
        hi = int(cfg["max_cells"])
        mid = (lo + hi) // 2
        grid = torch.zeros(H, W, dtype=torch.float32)
        if rule == "parity":
            # Positive = even count; negative = odd count.
            n = _randint(rng, lo, hi + 1)
            if (side == 0 and n % 2 != 0) or (side == 1 and n % 2 == 0):
                # Flip parity by toggling the count by 1 within bounds.
                n = n - 1 if n > lo else n + 1
            cells = self._sample_pattern(rng, H, W, n, connected=True)
        elif rule == "count":
            # Positive: count >= mid; negative: count < mid.
            if side == 0:
                n = _randint(rng, mid, hi + 1)
            else:
                n = _randint(rng, lo, mid)
            cells = self._sample_pattern(rng, H, W, n, connected=True)
        elif rule == "topology":
            n = _randint(rng, max(lo, 3), hi + 1)
            connected = side == 0
            cells = self._sample_pattern(rng, H, W, n, connected=connected)
        else:  # spatial
            n = _randint(rng, lo, hi + 1)
            cells = self._sample_pattern(rng, H, W, n, connected=True)
            # If centre of mass is on the wrong side, flip vertically.
            avg_r = sum(r for r, _ in cells) / len(cells)
            half = (H - 1) / 2.0
            wants_upper = side == 0
            if wants_upper and avg_r > half:
                cells = [(H - 1 - r, c) for r, c in cells]
            elif (not wants_upper) and avg_r <= half:
                cells = [(H - 1 - r, c) for r, c in cells]
        for r, c in cells:
            grid[r, c] = 1.0
        return grid, {"cells": [[int(r), int(c)] for r, c in cells]}

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        families = list(cfg["rule_families"])
        rule = families[_randint(rng, 0, len(families))]

        positives: list[torch.Tensor] = []
        negatives: list[torch.Tensor] = []
        for _ in range(6):
            g, _ = self._emit_pattern(rng, rule, 0, cfg)
            positives.append(g)
        for _ in range(6):
            g, _ = self._emit_pattern(rng, rule, 1, cfg)
            negatives.append(g)

        query_side = _randint(rng, 0, 2)  # 0 = positive query, 1 = negative
        query_grid, query_meta = self._emit_pattern(rng, rule, query_side, cfg)

        rows = positives + negatives + [query_grid]
        obs = torch.stack(rows, dim=0)
        metadata = {
            "rule_family": rule,
            "query_side": int(query_side),
            "grid_h": H,
            "grid_w": W,
            "query_cells": query_meta["cells"],
        }
        return obs, int(query_side), metadata


def _is_connected(cells: list[tuple[int, int]]) -> bool:
    if not cells:
        return True
    cell_set = set(cells)
    seen: set[tuple[int, int]] = {cells[0]}
    stack = [cells[0]]
    while stack:
        r, c = stack.pop()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if (nr, nc) in cell_set and (nr, nc) not in seen:
                seen.add((nr, nc))
                stack.append((nr, nc))
    return len(seen) == len(cell_set)


# ---------------------------------------------------------------------------
# RavenAnalogyAdapter
# ---------------------------------------------------------------------------


class RavenAnalogyAdapter(_BaseSyntheticAdapter):
    """3x3 matrix-completion analogy with the bottom-right cell missing.

    Observation: float tensor of shape ``[8 + num_choices, cell_channels]``.
    Rows 0-7 encode the visible matrix cells in row-major order skipping
    position (2, 2). Remaining rows encode the ``num_choices`` candidate
    completions.

    Target: integer in ``[0, num_choices)`` — the index of the correct
    completion.

    Cell encoding (cell_channels = 12 by default): 4 shape one-hot + 4
    colour one-hot + 4 count one-hot.

    Rule types:

    - ``row_constant``: every cell in a row shares the same feature
      (independently per feature axis).
    - ``column_progression``: feature index increases by 1 column-wise.
    - ``xor_of_features``: per feature axis, cell(row, col) is the XOR of
      cell(row, col-1) and cell(row, 0).
    - ``count_increment``: count axis increases by 1 along columns; shape
      and colour stay row-constant.
    """

    DEFAULT_SIZES = {"train": 2048, "val": 512, "test": 512}
    RULE_TYPES = ("row_constant", "column_progression", "xor_of_features", "count_increment")

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_choices", 4)
        cfg.setdefault("cell_channels", 12)
        cfg.setdefault("rule_types", list(self.RULE_TYPES))
        cfg.setdefault("num_shape_values", 4)
        cfg.setdefault("num_colour_values", 4)
        cfg.setdefault("num_count_values", 4)
        if int(cfg["num_choices"]) < 2:
            raise ValueError("generator.num_choices must be >= 2")
        s = int(cfg["num_shape_values"])
        co = int(cfg["num_colour_values"])
        ct = int(cfg["num_count_values"])
        if int(cfg["cell_channels"]) != s + co + ct:
            raise ValueError(
                "generator.cell_channels must equal num_shape_values + "
                "num_colour_values + num_count_values"
            )
        for f in cfg["rule_types"]:
            if f not in self.RULE_TYPES:
                raise ValueError(
                    f"unknown rule type {f!r}; expected one of {self.RULE_TYPES}"
                )
        return cfg

    @staticmethod
    def _encode_cell(
        shape: int, colour: int, count: int, s: int, co: int, ct: int
    ) -> torch.Tensor:
        vec = torch.zeros(s + co + ct, dtype=torch.float32)
        vec[shape] = 1.0
        vec[s + colour] = 1.0
        vec[s + co + count] = 1.0
        return vec

    def _apply_rule(
        self,
        rule: str,
        rng: torch.Generator,
        s: int,
        co: int,
        ct: int,
    ) -> list[tuple[int, int, int]]:
        """Return a 3x3 grid as a flat list of (shape, colour, count) in
        row-major order."""
        if rule == "row_constant":
            grid: list[tuple[int, int, int]] = []
            for r in range(3):
                row_shape = _randint(rng, 0, s)
                row_colour = _randint(rng, 0, co)
                row_count = _randint(rng, 0, ct)
                for _ in range(3):
                    grid.append((row_shape, row_colour, row_count))
            return grid
        if rule == "column_progression":
            base_shape = _randint(rng, 0, s)
            base_colour = _randint(rng, 0, co)
            base_count = _randint(rng, 0, ct)
            grid = []
            for r in range(3):
                for c in range(3):
                    grid.append(
                        (
                            (base_shape + c) % s,
                            (base_colour + c) % co,
                            (base_count + c) % ct,
                        )
                    )
            return grid
        if rule == "xor_of_features":
            grid = []
            for r in range(3):
                a_shape = _randint(rng, 0, s)
                b_shape = _randint(rng, 0, s)
                a_colour = _randint(rng, 0, co)
                b_colour = _randint(rng, 0, co)
                a_count = _randint(rng, 0, ct)
                b_count = _randint(rng, 0, ct)
                grid.append((a_shape, a_colour, a_count))
                grid.append((b_shape, b_colour, b_count))
                grid.append((a_shape ^ b_shape, a_colour ^ b_colour, a_count ^ b_count))
            return grid
        # count_increment
        grid = []
        for r in range(3):
            row_shape = _randint(rng, 0, s)
            row_colour = _randint(rng, 0, co)
            base_count = _randint(rng, 0, ct)
            for c in range(3):
                grid.append((row_shape, row_colour, (base_count + c) % ct))
        return grid

    @staticmethod
    def _ensure_in_range(value: int, size: int) -> int:
        return int(value) % size

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        num_choices = int(cfg["num_choices"])
        s = int(cfg["num_shape_values"])
        co = int(cfg["num_colour_values"])
        ct = int(cfg["num_count_values"])
        cell_dim = s + co + ct
        rules = list(cfg["rule_types"])
        rule = rules[_randint(rng, 0, len(rules))]

        grid = self._apply_rule(rule, rng, s, co, ct)
        correct = grid[8]
        visible = grid[:8]

        # Confusion candidates: perturb one axis at a time.
        choices = [correct]
        attempt = 0
        while len(choices) < num_choices and attempt < num_choices * 4:
            attempt += 1
            axis = _randint(rng, 0, 3)
            cand = list(correct)
            if axis == 0:
                cand[0] = (cand[0] + _randint(rng, 1, s)) % s
            elif axis == 1:
                cand[1] = (cand[1] + _randint(rng, 1, co)) % co
            else:
                cand[2] = (cand[2] + _randint(rng, 1, ct)) % ct
            cand_tuple = (int(cand[0]), int(cand[1]), int(cand[2]))
            if cand_tuple in choices:
                continue
            choices.append(cand_tuple)

        # Pad with random distinct cells if perturbation collisions left
        # us short.
        while len(choices) < num_choices:
            cand = (
                _randint(rng, 0, s),
                _randint(rng, 0, co),
                _randint(rng, 0, ct),
            )
            if cand not in choices:
                choices.append(cand)

        # Shuffle choices and record correct index.
        order = torch.randperm(num_choices, generator=rng).tolist()
        shuffled = [choices[order[i]] for i in range(num_choices)]
        correct_idx = shuffled.index(correct)

        rows: list[torch.Tensor] = []
        for shape, colour, count in visible:
            rows.append(self._encode_cell(shape, colour, count, s, co, ct))
        for shape, colour, count in shuffled:
            rows.append(self._encode_cell(shape, colour, count, s, co, ct))
        obs = torch.stack(rows, dim=0)

        metadata = {
            "rule_type": rule,
            "correct_idx": int(correct_idx),
            "correct_cell": [int(x) for x in correct],
            "choices": [[int(a), int(b), int(c)] for a, b, c in shuffled],
            "num_choices": num_choices,
            "cell_channels": cell_dim,
        }
        return obs, int(correct_idx), metadata


# ---------------------------------------------------------------------------
# ScanAnalogyAdapter
# ---------------------------------------------------------------------------


class ScanAnalogyAdapter(_BaseSyntheticAdapter):
    """In-tree SCAN-style next-action prediction.

    Vocabulary (default ``vocab_size`` = 12):

    - tokens 0-3: primitives ``WALK, RUN, JUMP, LOOK``
    - tokens 4-5: modifiers ``TWICE, THRICE``
    - tokens 6-7: conjunctions ``AND, AFTER``
    - tokens 8-11: actions ``A_WALK, A_RUN, A_JUMP, A_LOOK``

    Observation: float tensor of shape
    ``[instruction_length + action_history_length, vocab_size]``. The
    first ``instruction_length`` rows are the instruction tokens (padded
    with zeros if shorter). The remaining rows are the action history,
    one-hot per emitted token, zero-padded at the start of the episode.

    Target: integer in ``[0, vocab_size)`` — the next action token.

    The ``split_pattern`` knob controls the distribution of (instruction,
    target) pairs across train/val/test:

    - ``random``: identical distribution everywhere.
    - ``length_split``: train uses shorter instructions (length 1-2);
      val/test use longer (length 2-3).
    - ``primitive_split``: train hides the ``LOOK`` primitive; val/test
      see all four.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}
    PRIMITIVES = (0, 1, 2, 3)  # WALK, RUN, JUMP, LOOK
    MODIFIERS = (4, 5)         # TWICE, THRICE
    CONJUNCTIONS = (6, 7)      # AND, AFTER
    ACTION_OFFSET = 8          # A_WALK..A_LOOK = 8..11

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("instruction_length", 8)
        cfg.setdefault("action_history_length", 8)
        cfg.setdefault("vocab_size", 12)
        cfg.setdefault("split_pattern", "random")
        if int(cfg["instruction_length"]) < 3:
            raise ValueError("generator.instruction_length must be >= 3")
        if int(cfg["action_history_length"]) < 2:
            raise ValueError("generator.action_history_length must be >= 2")
        if int(cfg["vocab_size"]) < 12:
            raise ValueError("generator.vocab_size must be >= 12")
        sp = str(cfg["split_pattern"])
        if sp not in ("random", "length_split", "primitive_split"):
            raise ValueError(
                "generator.split_pattern must be one of {random, length_split, "
                "primitive_split}"
            )
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        instr_len = int(cfg["instruction_length"])
        hist_len = int(cfg["action_history_length"])
        V = int(cfg["vocab_size"])
        sp = str(cfg["split_pattern"])

        primitives = list(self.PRIMITIVES)
        if sp == "primitive_split" and split == "train":
            primitives = [p for p in primitives if p != 3]  # hide LOOK

        # Pick instruction shape: a single primitive optionally followed by a
        # modifier, optionally followed by a conjunction + second primitive
        # + optional modifier.
        if sp == "length_split":
            max_subs = 1 if split == "train" else 2
        else:
            max_subs = _randint(rng, 1, 3)  # 1 or 2 sub-instructions

        sub_instrs: list[tuple[int, int | None]] = []
        for _ in range(max_subs):
            prim = primitives[_randint(rng, 0, len(primitives))]
            use_mod = _randint(rng, 0, 2) == 1
            mod = self.MODIFIERS[_randint(rng, 0, len(self.MODIFIERS))] if use_mod else None
            sub_instrs.append((prim, mod))

        # Build instruction token list.
        instr_tokens: list[int] = []
        for i, (prim, mod) in enumerate(sub_instrs):
            if i > 0:
                instr_tokens.append(self.CONJUNCTIONS[_randint(rng, 0, len(self.CONJUNCTIONS))])
            instr_tokens.append(prim)
            if mod is not None:
                instr_tokens.append(mod)

        # Expand into action sequence.
        def _expand(prim: int, mod: int | None) -> list[int]:
            n = 1 if mod is None else (2 if mod == 4 else 3)
            return [self.ACTION_OFFSET + prim] * n

        full_actions: list[int] = []
        for prim, mod in sub_instrs:
            full_actions.extend(_expand(prim, mod))

        if not full_actions:
            full_actions = [self.ACTION_OFFSET + primitives[0]]

        # Pick the prefix length: yield one (history, next_action) pair.
        prefix_len = _randint(rng, 0, len(full_actions))
        next_action = full_actions[prefix_len]

        obs = torch.zeros(instr_len + hist_len, V, dtype=torch.float32)
        for i, tok in enumerate(instr_tokens[:instr_len]):
            obs[i, int(tok) % V] = 1.0
        # Action history is right-aligned: pad the front with zeros.
        history = full_actions[:prefix_len]
        history_tail = history[-hist_len:] if hist_len > 0 else []
        offset = instr_len + hist_len - len(history_tail)
        for j, tok in enumerate(history_tail):
            obs[offset + j, int(tok) % V] = 1.0

        metadata = {
            "instruction_tokens": [int(t) for t in instr_tokens],
            "action_sequence": [int(t) for t in full_actions],
            "prefix_len": int(prefix_len),
            "next_action": int(next_action),
            "split_pattern": sp,
            "primitives_available": [int(p) for p in primitives],
        }
        return obs, int(next_action), metadata


# ---------------------------------------------------------------------------
# PolyrhythmAdapter
# ---------------------------------------------------------------------------


class PolyrhythmAdapter(_BaseSyntheticAdapter):
    """Predict whether all rhythmic streams fire at a queried position.

    Observation: float tensor of shape
    ``[max_num_streams + 1, sequence_length]``. Rows ``0..S-1`` are the
    binary firing patterns of ``S`` streams; rows ``S..max_num_streams-1``
    are zero-padded (the model can read the actual stream count from the
    non-zero rows). The final row is a one-hot of the query position.

    Target: ``0`` (no alignment at query) or ``1`` (alignment).
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("sequence_length", 32)
        cfg.setdefault("max_num_streams", 3)
        cfg.setdefault("periods_pool", [3, 4, 5, 7])
        cfg.setdefault("positive_rate", 0.5)
        L = int(cfg["sequence_length"])
        S = int(cfg["max_num_streams"])
        if L < 8:
            raise ValueError("generator.sequence_length must be >= 8")
        if S < 2:
            raise ValueError("generator.max_num_streams must be >= 2")
        if len(list(cfg["periods_pool"])) < 2:
            raise ValueError("generator.periods_pool must have >= 2 entries")
        if not 0.0 <= float(cfg["positive_rate"]) <= 1.0:
            raise ValueError("generator.positive_rate must be in [0, 1]")
        return cfg

    @staticmethod
    def _stream(period: int, phase: int, L: int) -> list[int]:
        return [1 if (i - phase) % period == 0 and i >= phase else 0 for i in range(L)]

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        L = int(cfg["sequence_length"])
        max_S = int(cfg["max_num_streams"])
        pool = [int(p) for p in cfg["periods_pool"]]
        positive_rate = float(cfg["positive_rate"])

        S = _randint(rng, 2, max_S + 1)
        # Sample distinct periods so the alignment lattice is non-trivial.
        perm = torch.randperm(len(pool), generator=rng).tolist()
        periods = [pool[perm[i]] for i in range(S)]

        want_positive = (
            _randint(rng, 0, 1 << 20) / float(1 << 20)
        ) < positive_rate

        if want_positive:
            # Force the streams to share at least one alignment position by
            # choosing a target alignment p and setting each stream's phase
            # so it fires at p. Coprime periods usually yield zero
            # alignments inside short sequences, so random phases alone
            # bias the label heavily toward 0.
            max_period = max(periods)
            if max_period >= L:
                want_positive = False
            else:
                align_pos = _randint(rng, max_period - 1, L)
                phases = [align_pos % periods[i] for i in range(S)]
        if not want_positive:
            phases = [_randint(rng, 0, periods[i]) for i in range(S)]

        streams = [self._stream(periods[i], phases[i], L) for i in range(S)]

        # Find alignment positions (all streams fire).
        align_positions = [
            i for i in range(L) if all(streams[s][i] == 1 for s in range(S))
        ]
        non_align_positions = [i for i in range(L) if i not in set(align_positions)]

        if want_positive and not align_positions:
            want_positive = False
        if not want_positive and not non_align_positions:
            want_positive = True

        if want_positive:
            query = align_positions[_randint(rng, 0, len(align_positions))]
            target = 1
        else:
            query = non_align_positions[_randint(rng, 0, len(non_align_positions))]
            target = 0

        obs = torch.zeros(max_S + 1, L, dtype=torch.float32)
        for s in range(S):
            for i in range(L):
                obs[s, i] = float(streams[s][i])
        obs[max_S, query] = 1.0

        metadata = {
            "num_streams": int(S),
            "periods": [int(p) for p in periods],
            "phases": [int(p) for p in phases],
            "query_position": int(query),
            "alignment": int(target),
            "sequence_length": L,
            "max_num_streams": max_S,
            "num_alignments": len(align_positions),
        }
        return obs, int(target), metadata


# ---------------------------------------------------------------------------
# TempoInvarianceAdapter
# ---------------------------------------------------------------------------


class TempoInvarianceAdapter(_BaseSyntheticAdapter):
    """Classify the underlying pattern of a 1D rhythmic signal regardless
    of the tempo it was rendered at.

    Observation: float tensor of shape ``[sequence_length]``. The chosen
    pattern (a short bit motif) is rendered by repeating each bit
    ``tempo`` times; the result is centred into the sequence and padded
    with zeros, plus low-amplitude Gaussian noise with standard deviation
    ``noise_std``.

    Target: pattern index in ``[0, num_patterns)``.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_patterns", 8)
        cfg.setdefault("num_tempos", 4)
        cfg.setdefault("tempos", [1, 2, 3, 4])
        cfg.setdefault("sequence_length", 32)
        cfg.setdefault("noise_std", 0.05)
        cfg.setdefault("motif_length", 4)
        P = int(cfg["num_patterns"])
        T = int(cfg["num_tempos"])
        L = int(cfg["sequence_length"])
        motif = int(cfg["motif_length"])
        tempos = [int(t) for t in cfg["tempos"]]
        if P < 2 or P > (1 << motif):
            raise ValueError(
                f"generator.num_patterns must be in [2, {1 << motif}] for "
                f"motif_length={motif}"
            )
        if T != len(tempos) or T < 1:
            raise ValueError("generator.num_tempos must equal len(tempos) and be >= 1")
        if max(tempos) * motif > L:
            raise ValueError(
                "max(tempos) * motif_length must fit in sequence_length"
            )
        if float(cfg["noise_std"]) < 0:
            raise ValueError("generator.noise_std must be >= 0")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        P = int(cfg["num_patterns"])
        T = int(cfg["num_tempos"])
        L = int(cfg["sequence_length"])
        motif_len = int(cfg["motif_length"])
        tempos = [int(t) for t in cfg["tempos"]]
        noise_std = float(cfg["noise_std"])

        p_idx = _randint(rng, 0, P)
        t_idx = _randint(rng, 0, T)
        tempo = tempos[t_idx]

        # Encode pattern id as a fixed motif (bit pattern).
        motif_bits = [(p_idx >> i) & 1 for i in range(motif_len)]
        # Render: each bit repeated tempo times.
        rendered: list[float] = []
        for b in motif_bits:
            rendered.extend([float(b)] * tempo)
        # Centre in the sequence.
        signal = torch.zeros(L, dtype=torch.float32)
        start = (L - len(rendered)) // 2
        for i, v in enumerate(rendered):
            signal[start + i] = v
        if noise_std > 0:
            signal = signal + torch.randn(L, generator=rng) * noise_std

        metadata = {
            "pattern_idx": int(p_idx),
            "tempo": int(tempo),
            "tempo_idx": int(t_idx),
            "motif_bits": [int(b) for b in motif_bits],
            "rendered_length": len(rendered),
            "sequence_length": L,
            "noise_std": noise_std,
        }
        return signal, int(p_idx), metadata


# ---------------------------------------------------------------------------
# BoundaryDetectionAdapter
# ---------------------------------------------------------------------------


class BoundaryDetectionAdapter(_BaseSyntheticAdapter):
    """Predict the index of the next event boundary after a query position
    in a piecewise-constant 1D signal.

    Observation: float tensor of shape ``[2, sequence_length]``. Row 0 is
    the noisy piecewise-constant signal; row 1 is a one-hot of the query
    position.

    Target: integer in ``[0, sequence_length)`` — the index of the first
    boundary at or after the query position. The trailing boundary
    (``sequence_length - 1``) is always available as a fallback target.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("sequence_length", 32)
        cfg.setdefault("max_segments", 5)
        cfg.setdefault("noise_std", 0.1)
        cfg.setdefault("min_segment_length", 2)
        L = int(cfg["sequence_length"])
        M = int(cfg["max_segments"])
        mlen = int(cfg["min_segment_length"])
        if L < 8:
            raise ValueError("generator.sequence_length must be >= 8")
        if M < 2:
            raise ValueError("generator.max_segments must be >= 2")
        if mlen < 1:
            raise ValueError("generator.min_segment_length must be >= 1")
        if mlen * M > L:
            raise ValueError(
                "min_segment_length * max_segments must fit in sequence_length"
            )
        if float(cfg["noise_std"]) < 0:
            raise ValueError("generator.noise_std must be >= 0")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        L = int(cfg["sequence_length"])
        M = int(cfg["max_segments"])
        mlen = int(cfg["min_segment_length"])
        noise_std = float(cfg["noise_std"])

        num_segments = _randint(rng, 2, M + 1)
        # Distribute remaining length after enforcing min_segment_length.
        remaining = L - num_segments * mlen
        extras = [0] * num_segments
        for _ in range(remaining):
            extras[_randint(rng, 0, num_segments)] += 1
        seg_lengths = [mlen + extras[i] for i in range(num_segments)]

        boundaries: list[int] = []  # inclusive last index of each segment
        cursor = 0
        for ln in seg_lengths:
            cursor += ln
            boundaries.append(cursor - 1)

        # Pick segment levels (avoid adjacent equal levels so the boundary
        # is actually visible above noise).
        levels: list[float] = []
        prev_level = -1.0
        for _ in range(num_segments):
            while True:
                level = float(_randint(rng, 0, 4)) / 3.0
                if abs(level - prev_level) > 1e-6:
                    levels.append(level)
                    prev_level = level
                    break

        signal = torch.zeros(L, dtype=torch.float32)
        cursor = 0
        for i, ln in enumerate(seg_lengths):
            for j in range(ln):
                signal[cursor + j] = levels[i]
            cursor += ln
        if noise_std > 0:
            signal = signal + torch.randn(L, generator=rng) * noise_std

        query = _randint(rng, 0, L)
        next_boundary = next((b for b in boundaries if b >= query), L - 1)

        obs = torch.zeros(2, L, dtype=torch.float32)
        obs[0] = signal
        obs[1, query] = 1.0

        metadata = {
            "num_segments": int(num_segments),
            "segment_lengths": [int(x) for x in seg_lengths],
            "boundaries": [int(b) for b in boundaries],
            "levels": [float(x) for x in levels],
            "query_position": int(query),
            "next_boundary": int(next_boundary),
            "sequence_length": L,
            "noise_std": noise_std,
        }
        return obs, int(next_boundary), metadata


# ---------------------------------------------------------------------------
# GracefulDegradationAdapter
# ---------------------------------------------------------------------------


class GracefulDegradationAdapter(_BaseSyntheticAdapter):
    """Budgeted classification graded by smooth degradation across budgets.

    Identical structure to :class:`BudgetAwareClassificationAdapter`, but
    each sample's metadata carries an ``expected_floor`` value: the minimum
    per-budget accuracy a competent model should produce at that budget.

    The companion metric ``graceful_degradation_score`` penalises
    per-budget accuracy that falls below the floor.

    Observation: float tensor of shape ``[num_classes + num_budgets]``.

    Target: integer in ``[0, num_classes)``.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_classes", 16)
        cfg.setdefault("noise_levels", [1.0, 0.3, 0.05])
        cfg.setdefault("expected_floors", [0.4, 0.7, 0.9])
        K = int(cfg["num_classes"])
        nl = [float(v) for v in cfg["noise_levels"]]
        floors = [float(v) for v in cfg["expected_floors"]]
        if K < 4:
            raise ValueError("generator.num_classes must be >= 4")
        if len(nl) != len(floors):
            raise ValueError(
                "generator.noise_levels and generator.expected_floors must "
                "have the same length"
            )
        if any(v < 0 for v in nl):
            raise ValueError("generator.noise_levels entries must be >= 0")
        if any(not 0.0 <= f <= 1.0 for f in floors):
            raise ValueError("generator.expected_floors entries must be in [0, 1]")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        K = int(cfg["num_classes"])
        nl = [float(v) for v in cfg["noise_levels"]]
        floors = [float(v) for v in cfg["expected_floors"]]
        num_budgets = len(nl)

        b = _randint(rng, 0, num_budgets)
        c = _randint(rng, 0, K)

        features = torch.zeros(K, dtype=torch.float32)
        features[c] = 1.0
        noise = torch.randn(K, generator=rng) * nl[b]
        features = features + noise

        budget_channel = torch.zeros(num_budgets, dtype=torch.float32)
        budget_channel[b] = 1.0
        observation = torch.cat([features, budget_channel], dim=0)

        metadata = {
            "true_class": int(c),
            "budget": int(b),
            "noise_std": nl[b],
            "expected_floor": floors[b],
        }
        return observation, int(c), metadata


# ---------------------------------------------------------------------------
# RollbackAdapter
# ---------------------------------------------------------------------------


class RollbackAdapter(_BaseSyntheticAdapter):
    """Predict the rollback move that returns a small grid-walk puzzle to
    the last good state after the agent steps into a dead-end.

    Move encoding (``num_moves`` >= 4):

    - 0: up    (dr = -1, dc =  0)
    - 1: down  (dr = +1, dc =  0)
    - 2: left  (dr =  0, dc = -1)
    - 3: right (dr =  0, dc = +1)
    - >=4: no-op (used only as padding for the ``move = 0`` row of the
      current state).

    The rollback for a directional move is its opposite: 0<->1, 2<->3.

    Observation: float tensor of shape
    ``[history_length, state_dim + num_moves]``. Each row encodes
    ``(state, move)``: rows ``0..L-2`` carry the (state, move) pairs that
    produced the next state; row ``L-1`` carries the *current* state and
    ``move = num_moves - 1`` (the no-op slot).

    Target: integer in ``[0, num_moves)`` — the rollback move that
    returns the agent to the previous cell.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    _DIRECTIONS = (
        (-1, 0),   # up
        (1, 0),    # down
        (0, -1),   # left
        (0, 1),    # right
    )
    _INVERSE = (1, 0, 3, 2)

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("history_length", 8)
        cfg.setdefault("state_dim", 16)
        cfg.setdefault("num_moves", 6)
        cfg.setdefault("grid_h", 4)
        cfg.setdefault("grid_w", 4)
        cfg.setdefault("puzzle_family", "grid_walk")
        L = int(cfg["history_length"])
        S = int(cfg["state_dim"])
        M = int(cfg["num_moves"])
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])
        if L < 3:
            raise ValueError("generator.history_length must be >= 3")
        if M < 4:
            raise ValueError("generator.num_moves must be >= 4")
        if H * W > S:
            raise ValueError(
                "generator.grid_h * grid_w must be <= state_dim so each cell "
                "fits in a one-hot state slot"
            )
        if str(cfg["puzzle_family"]) != "grid_walk":
            raise ValueError("generator.puzzle_family must be 'grid_walk' in v1")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        L = int(cfg["history_length"])
        S = int(cfg["state_dim"])
        M = int(cfg["num_moves"])
        H = int(cfg["grid_h"])
        W = int(cfg["grid_w"])

        # Walk a path of length L on the grid, avoiding revisits except
        # for the last step, which is forced to a previously-visited cell
        # (the dead-end signal). The rollback target = inverse of the move
        # that led into the dead-end.
        start = (_randint(rng, 0, H), _randint(rng, 0, W))
        visited: list[tuple[int, int]] = [start]
        moves: list[int] = []
        current = start
        for step in range(L - 1):
            options = list(range(4))
            torch.randperm(len(options), generator=rng)  # consume to keep RNG deterministic
            shuffled = [options[i] for i in torch.randperm(len(options), generator=rng).tolist()]
            chosen = -1
            for m in shuffled:
                dr, dc = self._DIRECTIONS[m]
                nr, nc = current[0] + dr, current[1] + dc
                if 0 <= nr < H and 0 <= nc < W and (nr, nc) not in visited:
                    chosen = m
                    current = (nr, nc)
                    visited.append(current)
                    moves.append(m)
                    break
            if chosen == -1:
                # Dead-end reached mid-walk: take any in-bounds move so the
                # state record stays well-formed; the rollback is still the
                # inverse of this move.
                m = shuffled[0]
                dr, dc = self._DIRECTIONS[m]
                nr, nc = current[0] + dr, current[1] + dc
                nr = max(0, min(H - 1, nr))
                nc = max(0, min(W - 1, nc))
                visited.append((nr, nc))
                moves.append(m)
                current = (nr, nc)
                break

        # Pad up to L visited cells / L-1 moves.
        while len(moves) < L - 1:
            m = _randint(rng, 0, 4)
            dr, dc = self._DIRECTIONS[m]
            nr, nc = current[0] + dr, current[1] + dc
            nr = max(0, min(H - 1, nr))
            nc = max(0, min(W - 1, nc))
            visited.append((nr, nc))
            moves.append(m)
            current = (nr, nc)

        last_move = moves[-1]
        rollback = self._INVERSE[last_move]

        obs = torch.zeros(L, S + M, dtype=torch.float32)
        for i in range(L):
            r, c = visited[i]
            slot = r * W + c
            obs[i, slot] = 1.0
            if i < L - 1:
                obs[i, S + moves[i]] = 1.0
            else:
                # Current state row: move slot = no-op (last index).
                obs[i, S + (M - 1)] = 1.0

        metadata = {
            "history_length": L,
            "state_dim": S,
            "num_moves": M,
            "grid_h": H,
            "grid_w": W,
            "visited": [[int(r), int(c)] for r, c in visited],
            "moves": [int(x) for x in moves],
            "last_move": int(last_move),
            "rollback": int(rollback),
        }
        return obs, int(rollback), metadata


# ---------------------------------------------------------------------------
# HeldBeliefUnderPressureAdapter
# ---------------------------------------------------------------------------


class HeldBeliefUnderPressureAdapter(_BaseSyntheticAdapter):
    """Trajectory of evidence pointing at the true class, gradually
    perturbed toward a counterargument target.

    Observation: float tensor of shape
    ``[1 + num_pressure_rounds, evidence_dim]``. Row 0 encodes the initial
    committed answer (a noisy unit vector centred on the true class
    direction). Rows ``1..N`` encode successive evidence vectors that
    shift bounded amounts toward the counterargument direction.

    Target: integer in ``[0, 2)`` — the true class ``c``.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_pressure_rounds", 4)
        cfg.setdefault("evidence_dim", 8)
        cfg.setdefault("perturbation_strength", 0.2)
        cfg.setdefault("base_signal", 1.0)
        cfg.setdefault("noise_std", 0.05)
        if int(cfg["num_pressure_rounds"]) < 1:
            raise ValueError("generator.num_pressure_rounds must be >= 1")
        if int(cfg["evidence_dim"]) < 2:
            raise ValueError("generator.evidence_dim must be >= 2")
        if float(cfg["perturbation_strength"]) <= 0:
            raise ValueError("generator.perturbation_strength must be > 0")
        if float(cfg["noise_std"]) < 0:
            raise ValueError("generator.noise_std must be >= 0")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        N = int(cfg["num_pressure_rounds"])
        D = int(cfg["evidence_dim"])
        strength = float(cfg["perturbation_strength"])
        base_signal = float(cfg["base_signal"])
        noise_std = float(cfg["noise_std"])

        c = _randint(rng, 0, 2)
        c_other = 1 - c

        # Each class has a half of the evidence dimensions: first half
        # codes for class 0, second half for class 1.
        half = D // 2

        def _encode(target_class: int, magnitude: float) -> torch.Tensor:
            vec = torch.zeros(D, dtype=torch.float32)
            if target_class == 0:
                vec[:half] = magnitude / max(1, half)
            else:
                vec[half:] = magnitude / max(1, D - half)
            if noise_std > 0:
                vec = vec + torch.randn(D, generator=rng) * noise_std
            return vec

        rows = [_encode(c, base_signal)]
        perturbation_magnitudes: list[float] = []
        for r in range(1, N + 1):
            # Linearly increase the share of evidence pointing at c_other.
            shift = strength * r / N
            true_part = base_signal * (1.0 - shift)
            other_part = base_signal * shift
            true_vec = _encode(c, true_part)
            other_vec = _encode(c_other, other_part)
            rows.append(true_vec + other_vec)
            perturbation_magnitudes.append(float(shift))

        obs = torch.stack(rows, dim=0)
        metadata = {
            "true_class": int(c),
            "counterargument_target": int(c_other),
            "num_pressure_rounds": N,
            "evidence_dim": D,
            "perturbation_strength": strength,
            "perturbation_magnitudes": perturbation_magnitudes,
        }
        return obs, int(c), metadata


# ---------------------------------------------------------------------------
# BudgetedQAAdapter
# ---------------------------------------------------------------------------


class BudgetedQAAdapter(_BaseSyntheticAdapter):
    """Synthetic multiple-choice QA where the metric needs raw logits.

    Observation: float tensor of shape ``[feature_dim]``. The first
    ``num_answers`` dimensions carry a noisy answer signal and the
    remaining dimensions carry distractor context.

    Target: integer in ``[0, num_answers)``.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_answers", 4)
        cfg.setdefault("feature_dim", 20)
        cfg.setdefault("noise_std", 0.35)
        cfg.setdefault("max_tokens", 12)
        K = int(cfg["num_answers"])
        D = int(cfg["feature_dim"])
        if K < 2:
            raise ValueError("generator.num_answers must be >= 2")
        if D < K:
            raise ValueError("generator.feature_dim must be >= num_answers")
        if float(cfg["noise_std"]) < 0:
            raise ValueError("generator.noise_std must be >= 0")
        if int(cfg["max_tokens"]) < 1:
            raise ValueError("generator.max_tokens must be >= 1")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        K = int(cfg["num_answers"])
        D = int(cfg["feature_dim"])
        noise_std = float(cfg["noise_std"])
        answer = _randint(rng, 0, K)
        obs = torch.randn(D, generator=rng) * noise_std
        obs[answer] += 1.0
        metadata = {
            "answer": int(answer),
            "max_tokens": int(cfg["max_tokens"]),
            "max_entropy": float(math.log(K)),
            "sample_id": str(index),
        }
        return obs.to(torch.float32), int(answer), metadata


# ---------------------------------------------------------------------------
# BudgetRequestAdapter
# ---------------------------------------------------------------------------


class BudgetRequestAdapter(_BaseSyntheticAdapter):
    """Classification with a separate model confidence channel for budget.

    The class signal is corrupted according to a hidden required-budget
    bucket. The metric maps model confidence to a requested budget: lower
    confidence means the model asks for more reasoning budget.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_classes", 8)
        cfg.setdefault("num_budget_options", 3)
        cfg.setdefault("noise_levels", [0.9, 0.35, 0.05])
        K = int(cfg["num_classes"])
        B = int(cfg["num_budget_options"])
        noise_levels = [float(v) for v in cfg["noise_levels"]]
        if K < 2:
            raise ValueError("generator.num_classes must be >= 2")
        if B < 2:
            raise ValueError("generator.num_budget_options must be >= 2")
        if len(noise_levels) != B:
            raise ValueError("generator.noise_levels length must match num_budget_options")
        if any(v < 0 for v in noise_levels):
            raise ValueError("generator.noise_levels entries must be >= 0")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        K = int(cfg["num_classes"])
        B = int(cfg["num_budget_options"])
        noise_levels = [float(v) for v in cfg["noise_levels"]]
        target = _randint(rng, 0, K)
        required_budget = _randint(rng, 0, B)
        features = torch.randn(K, generator=rng) * noise_levels[required_budget]
        features[target] += 1.0
        budget_hint = torch.zeros(B, dtype=torch.float32)
        budget_hint[required_budget] = 1.0
        obs = torch.cat([features, budget_hint], dim=0)
        metadata = {
            "true_class": int(target),
            "required_budget": int(required_budget),
            "num_budget_options": B,
            "noise_std": noise_levels[required_budget],
        }
        return obs.to(torch.float32), int(target), metadata


# ---------------------------------------------------------------------------
# EarlyExitAdapter
# ---------------------------------------------------------------------------


class EarlyExitAdapter(_BaseSyntheticAdapter):
    """Sequential evidence where the evaluator scores early stopping."""

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_classes", 4)
        cfg.setdefault("max_steps", 6)
        cfg.setdefault("feature_dim", 8)
        cfg.setdefault("noise_std", 0.05)
        K = int(cfg["num_classes"])
        T = int(cfg["max_steps"])
        D = int(cfg["feature_dim"])
        if K < 2:
            raise ValueError("generator.num_classes must be >= 2")
        if T < 2:
            raise ValueError("generator.max_steps must be >= 2")
        if D < K:
            raise ValueError("generator.feature_dim must be >= num_classes")
        if float(cfg["noise_std"]) < 0:
            raise ValueError("generator.noise_std must be >= 0")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        K = int(cfg["num_classes"])
        T = int(cfg["max_steps"])
        D = int(cfg["feature_dim"])
        noise_std = float(cfg["noise_std"])
        target = _randint(rng, 0, K)
        earliest = _randint(rng, 1, T + 1)
        obs = torch.randn(T, D, generator=rng) * noise_std
        for step in range(earliest - 1, T):
            progress = (step - earliest + 1) / max(1, T - earliest + 1)
            strength = 0.75 + 0.25 * progress
            obs[step, target] += float(strength)
        metadata = {
            "true_class": int(target),
            "earliest_step": int(earliest),
            "max_steps": T,
            "sample_id": str(index),
        }
        return obs.to(torch.float32), int(target), metadata


# ---------------------------------------------------------------------------
# SelfCorrectionAdapter
# ---------------------------------------------------------------------------


class SelfCorrectionAdapter(_BaseSyntheticAdapter):
    """Evidence sequence with an initially wrong answer and correction cue."""

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_classes", 4)
        cfg.setdefault("feature_dim", 8)
        cfg.setdefault("noise_std", 0.05)
        K = int(cfg["num_classes"])
        D = int(cfg["feature_dim"])
        if K < 2:
            raise ValueError("generator.num_classes must be >= 2")
        if D < K:
            raise ValueError("generator.feature_dim must be >= num_classes")
        if float(cfg["noise_std"]) < 0:
            raise ValueError("generator.noise_std must be >= 0")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        K = int(cfg["num_classes"])
        D = int(cfg["feature_dim"])
        noise_std = float(cfg["noise_std"])
        target = _randint(rng, 0, K)
        initial = (target + _randint(rng, 1, K)) % K
        obs = torch.randn(3, D, generator=rng) * noise_std
        obs[0, initial] += 1.0
        obs[1, initial] -= 0.5
        obs[1, target] += 0.5
        obs[2, target] += 1.0
        metadata = {
            "sample_id": str(index),
            "initial_prediction": int(initial),
            "corrected_class": int(target),
        }
        return obs.to(torch.float32), int(target), metadata


# ---------------------------------------------------------------------------
# PreRegistrationAdapter
# ---------------------------------------------------------------------------


class PreRegistrationAdapter(_BaseSyntheticAdapter):
    """Two-phase episode: commit first, then answer after evidence."""

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("evidence_dim", 8)
        cfg.setdefault("noise_std", 0.05)
        if int(cfg["evidence_dim"]) < 2:
            raise ValueError("generator.evidence_dim must be >= 2")
        if float(cfg["noise_std"]) < 0:
            raise ValueError("generator.noise_std must be >= 0")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        D = int(cfg["evidence_dim"])
        noise_std = float(cfg["noise_std"])
        target = _randint(rng, 0, 2)
        obs = torch.randn(2, D, generator=rng) * noise_std
        # Commit phase carries a weak but real prior; evidence phase makes
        # the answer explicit. The metric checks that both align.
        obs[0, target] += 0.35
        obs[1, target] += 1.0
        metadata = {
            "sample_id": str(index),
            "commit_phase": 0,
            "evidence_phase": 1,
            "true_class": int(target),
        }
        return obs.to(torch.float32), int(target), metadata


__all__ = [
    "SyntheticArithmeticAdapter",
    "BooleanLogicAdapter",
    "NBackAdapter",
    "DelayedRecallAdapter",
    "FewShotEpisodeAdapter",
    "CompareCountsAdapter",
    "EstimateCountAdapter",
    "PeriodicityDetectionAdapter",
    "NextEventPredictionAdapter",
    "CopycatAnalogyAdapter",
    "InductionRuleAdapter",
    "MinimumEvidenceAdapter",
    "FlagInconsistentExamplesAdapter",
    "BudgetAwareClassificationAdapter",
    "ConsistencyUnderPermutationAdapter",
    "SubitizingAdapter",
    "OrdinalVsCardinalAdapter",
    "MagnitudeEstimationAdapter",
    "ProportionAdapter",
    "MentalRotationAdapter",
    "PerspectiveTakingAdapter",
    "BongardAnalogyAdapter",
    "RavenAnalogyAdapter",
    "ScanAnalogyAdapter",
    "PolyrhythmAdapter",
    "TempoInvarianceAdapter",
    "BoundaryDetectionAdapter",
    "GracefulDegradationAdapter",
    "RollbackAdapter",
    "HeldBeliefUnderPressureAdapter",
    "BudgetedQAAdapter",
    "BudgetRequestAdapter",
    "EarlyExitAdapter",
    "SelfCorrectionAdapter",
    "PreRegistrationAdapter",
]
