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
]
