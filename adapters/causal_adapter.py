"""Causal-reasoning adapters built on the small SEM DSL in
:mod:`adapters.causal_dsl`.

Each adapter follows the same procedural-generator contract as the
synthetic family: deterministic from ``(seed, split, index)``, no
downloads, balanced classes, finite-loss engine smoke.
"""

from __future__ import annotations

from typing import Any

import torch

from adapters.causal_dsl import (
    StructuralEquationModel,
    sample_counterfactual,
    sample_interventional,
    sample_observational,
    sample_observational_with_noise,
)
from adapters.synthetic_adapter import _BaseSyntheticAdapter, _randint


def _build_linear_chain_sem(
    rng: torch.Generator, num_nodes: int, noise_std: float
) -> tuple[StructuralEquationModel, list[float]]:
    """Build a linear chain ``x0 -> x1 -> ... -> x_{n-1}`` SEM with random
    coefficients in ``[-2, 2]``. Returns the SEM and the coefficient list
    used so adapters can recompute propagation analytically.
    """
    sem = StructuralEquationModel()
    coeffs: list[float] = []
    # x0 has no parents: f(_, noise) = noise.
    sem.add_node("x0", [], lambda parents, noise: noise, noise_std=noise_std)
    for i in range(1, num_nodes):
        coeff = float(_randint(rng, 0, 1 << 20)) / float(1 << 20) * 4.0 - 2.0
        if abs(coeff) < 0.3:
            coeff = 0.3 if coeff >= 0 else -0.3
        coeffs.append(coeff)
        parent = f"x{i - 1}"

        def _make_eq(c: float, p: str):
            return lambda parents, noise: c * parents[p] + noise

        sem.add_node(
            f"x{i}", [parent], _make_eq(coeff, parent), noise_std=noise_std
        )
    return sem, coeffs


def _bucket_edges(num_buckets: int, lo: float, hi: float) -> list[float]:
    step = (hi - lo) / num_buckets
    return [lo + i * step for i in range(num_buckets + 1)]


def _bucket_of(value: float, edges: list[float]) -> int:
    # Clip to range, return index in [0, num_buckets).
    if value <= edges[0]:
        return 0
    if value >= edges[-1]:
        return len(edges) - 2
    for i in range(len(edges) - 1):
        if edges[i] <= value < edges[i + 1]:
            return i
    return len(edges) - 2


# ---------------------------------------------------------------------------
# CausalInterventionAdapter
# ---------------------------------------------------------------------------


class CausalInterventionAdapter(_BaseSyntheticAdapter):
    """Predict the post-intervention bucket of a downstream node.

    Observation: float tensor of shape ``[num_nodes, num_nodes + 4]``.
    Per-node features:

    - one-hot identity (size ``num_nodes``)
    - observed marginal mean (1)
    - observed marginal std (1)
    - intervention indicator (1)
    - intervention value (1)

    Target: bucket index in ``[0, num_buckets)`` for the post-intervention
    expected value of the query node (the last node in the chain).
    """

    DEFAULT_SIZES = {"train": 2048, "val": 512, "test": 512}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_nodes", 4)
        cfg.setdefault("num_buckets", 5)
        cfg.setdefault("num_obs_samples", 16)
        cfg.setdefault("noise_std", 0.5)
        cfg.setdefault("bucket_lo", -6.0)
        cfg.setdefault("bucket_hi", 6.0)
        if int(cfg["num_nodes"]) < 3:
            raise ValueError("generator.num_nodes must be >= 3")
        if int(cfg["num_buckets"]) < 2:
            raise ValueError("generator.num_buckets must be >= 2")
        if int(cfg["num_obs_samples"]) < 4:
            raise ValueError("generator.num_obs_samples must be >= 4")
        if float(cfg["noise_std"]) < 0:
            raise ValueError("generator.noise_std must be >= 0")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        N = int(cfg["num_nodes"])
        B = int(cfg["num_buckets"])
        num_obs = int(cfg["num_obs_samples"])
        noise_std = float(cfg["noise_std"])
        edges = _bucket_edges(B, float(cfg["bucket_lo"]), float(cfg["bucket_hi"]))

        # Build a fresh SEM per sample so the adapter does not over-fit
        # to a single graph.
        sem, coeffs = _build_linear_chain_sem(rng, N, noise_std)
        # Coeffs has N-1 entries: coeffs[i] = edge from x_i to x_{i+1}.

        # Choose a target bucket first so labels stay balanced. Compute the
        # scaling from intervention value at node ``do_node`` to query node
        # x_{N-1}: it is the product of coefficients along the path.
        do_node_idx = _randint(rng, 0, N - 1)
        scaling = 1.0
        for j in range(do_node_idx, N - 1):
            scaling *= coeffs[j]
        if abs(scaling) < 1e-3:
            scaling = 0.3 if scaling >= 0 else -0.3

        target_bucket = _randint(rng, 0, B)
        mid = (edges[target_bucket] + edges[target_bucket + 1]) / 2.0
        intervention_value = max(-3.0, min(3.0, mid / scaling))

        # Sample observational data to populate marginal stats.
        obs_samples = sample_observational(sem, rng, num_obs)
        means = []
        stds = []
        for node in sem.nodes:
            values = torch.tensor([s[node] for s in obs_samples], dtype=torch.float32)
            means.append(float(values.mean().item()))
            stds.append(float(values.std().item()))

        # Compute the deterministic post-intervention expected value of the
        # query node (noise zero). The propagation scaling equals
        # ``scaling`` above, and any nodes upstream of ``do_node`` decouple
        # because do() severs incoming edges. Expected value is just
        # ``scaling * intervention_value`` (downstream noise has zero mean).
        post_intervention_expected = scaling * intervention_value
        post_bucket = _bucket_of(post_intervention_expected, edges)

        do_node = sem.nodes[do_node_idx]
        features = torch.zeros(N, N + 4, dtype=torch.float32)
        for i in range(N):
            features[i, i] = 1.0  # one-hot identity
            features[i, N] = means[i]
            features[i, N + 1] = stds[i]
            if i == do_node_idx:
                features[i, N + 2] = 1.0
                features[i, N + 3] = intervention_value

        metadata = {
            "num_nodes": N,
            "num_buckets": B,
            "do_node": do_node,
            "do_node_idx": int(do_node_idx),
            "intervention_value": float(intervention_value),
            "scaling": float(scaling),
            "expected_value": float(post_intervention_expected),
            "target_bucket": int(post_bucket),
            "coeffs": coeffs,
        }
        return features, int(post_bucket), metadata


# ---------------------------------------------------------------------------
# CausalConfounderAdapter
# ---------------------------------------------------------------------------


class CausalConfounderAdapter(_BaseSyntheticAdapter):
    """Decide whether the X-Y correlation is explained by a third variable.

    Observation: float tensor of shape ``[num_features, num_obs_samples]``.
    Each row is the observed marginal series for one candidate variable.

    Target: ``0`` (no confounder, structure X -> Y) or ``1`` (confounder
    present, structure Z -> X, Z -> Y).
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_features", 3)
        cfg.setdefault("num_obs_samples", 32)
        cfg.setdefault("noise_std", 1.0)
        cfg.setdefault("coeff", 1.5)
        if int(cfg["num_features"]) < 3:
            raise ValueError("generator.num_features must be >= 3")
        if int(cfg["num_obs_samples"]) < 8:
            raise ValueError("generator.num_obs_samples must be >= 8")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        F = int(cfg["num_features"])
        S = int(cfg["num_obs_samples"])
        noise_std = float(cfg["noise_std"])
        coeff = float(cfg["coeff"])

        has_confounder = _randint(rng, 0, 2)
        sem = StructuralEquationModel()
        if has_confounder == 1:
            sem.add_node("Z", [], lambda p, n: n, noise_std=noise_std)
            sem.add_node(
                "X",
                ["Z"],
                lambda p, n, c=coeff: c * p["Z"] + n,
                noise_std=noise_std,
            )
            sem.add_node(
                "Y",
                ["Z"],
                lambda p, n, c=coeff: c * p["Z"] + n,
                noise_std=noise_std,
            )
            nodes_order = ["X", "Y", "Z"]
        else:
            sem.add_node("X", [], lambda p, n: n, noise_std=noise_std)
            sem.add_node(
                "Y",
                ["X"],
                lambda p, n, c=coeff: c * p["X"] + n,
                noise_std=noise_std,
            )
            sem.add_node("Z", [], lambda p, n: n, noise_std=noise_std)
            nodes_order = ["X", "Y", "Z"]

        obs = sample_observational(sem, rng, S)
        features = torch.zeros(F, S, dtype=torch.float32)
        for i, name in enumerate(nodes_order[:F]):
            for j, sample in enumerate(obs):
                features[i, j] = float(sample[name])

        metadata = {
            "has_confounder": int(has_confounder),
            "num_features": F,
            "num_obs_samples": S,
            "feature_order": nodes_order[:F],
        }
        return features, int(has_confounder), metadata


# ---------------------------------------------------------------------------
# CausalCounterfactualAdapter
# ---------------------------------------------------------------------------


class CausalCounterfactualAdapter(_BaseSyntheticAdapter):
    """Predict the counterfactual bucket of a query node when a single
    upstream node is set to a different value, holding all other noise
    constant.

    Observation: float tensor of shape ``[num_nodes + 1, feature_dim]``.
    Rows ``0..num_nodes-1`` encode the observed trajectory (one-hot node
    identity, observed value). The last row encodes the counterfactual
    intervention (which node, what value).

    Target: bucket index in ``[0, num_buckets)`` of the counterfactual
    query-node value.
    """

    DEFAULT_SIZES = {"train": 2048, "val": 512, "test": 512}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_nodes", 4)
        cfg.setdefault("num_buckets", 5)
        cfg.setdefault("noise_std", 0.5)
        cfg.setdefault("bucket_lo", -8.0)
        cfg.setdefault("bucket_hi", 8.0)
        if int(cfg["num_nodes"]) < 3:
            raise ValueError("generator.num_nodes must be >= 3")
        if int(cfg["num_buckets"]) < 2:
            raise ValueError("generator.num_buckets must be >= 2")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        N = int(cfg["num_nodes"])
        B = int(cfg["num_buckets"])
        noise_std = float(cfg["noise_std"])
        edges = _bucket_edges(B, float(cfg["bucket_lo"]), float(cfg["bucket_hi"]))
        feature_dim = N + 2  # one-hot identity + observed value + cf value

        sem, coeffs = _build_linear_chain_sem(rng, N, noise_std)
        observed = sample_observational_with_noise(sem, rng, 1)[0]

        do_node_idx = _randint(rng, 0, N - 1)
        do_node = sem.nodes[do_node_idx]
        # Pick a counterfactual value within a sensible range.
        cf_value = float(_randint(rng, 0, 1 << 20)) / float(1 << 20) * 6.0 - 3.0
        cf_result = sample_counterfactual(
            sem, observed, do_node, cf_value
        )
        query_value = float(cf_result[sem.nodes[-1]])
        target_bucket = _bucket_of(query_value, edges)

        obs = torch.zeros(N + 1, feature_dim, dtype=torch.float32)
        for i, name in enumerate(sem.nodes):
            obs[i, i] = 1.0
            obs[i, N] = float(observed[name])
        # Counterfactual row: one-hot the do_node identity and the cf value.
        obs[N, do_node_idx] = 1.0
        obs[N, N + 1] = cf_value

        metadata = {
            "num_nodes": N,
            "num_buckets": B,
            "do_node": do_node,
            "do_node_idx": int(do_node_idx),
            "cf_value": float(cf_value),
            "cf_query_value": float(query_value),
            "target_bucket": int(target_bucket),
            "coeffs": coeffs,
        }
        return obs, int(target_bucket), metadata


# ---------------------------------------------------------------------------
# CausalExperimentDesignAdapter
# ---------------------------------------------------------------------------


class CausalExperimentDesignAdapter(_BaseSyntheticAdapter):
    """Pick the next intervention node that an information-gain-greedy
    oracle would pick.

    Observation: float tensor of shape ``[num_nodes, history_dim]``. Per
    node, the features are: a count of past interventions on the node and
    the mean / std of the observed responses on previous rounds.

    Target: integer in ``[0, num_nodes)`` — the oracle's next choice. The
    oracle prefers nodes that have been intervened on the fewest times
    (round-robin baseline) and breaks ties by preferring deeper nodes.
    """

    DEFAULT_SIZES = {"train": 2048, "val": 512, "test": 512}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("num_nodes", 4)
        cfg.setdefault("history_dim", 4)
        cfg.setdefault("max_rounds", 6)
        cfg.setdefault("noise_std", 0.5)
        if int(cfg["num_nodes"]) < 3:
            raise ValueError("generator.num_nodes must be >= 3")
        if int(cfg["history_dim"]) < 3:
            raise ValueError("generator.history_dim must be >= 3")
        if int(cfg["max_rounds"]) < 1:
            raise ValueError("generator.max_rounds must be >= 1")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        N = int(cfg["num_nodes"])
        H = int(cfg["history_dim"])
        max_rounds = int(cfg["max_rounds"])
        noise_std = float(cfg["noise_std"])

        sem, coeffs = _build_linear_chain_sem(rng, N, noise_std)

        # Simulate t past rounds. Each round: pick a node, intervene with
        # value ~ Uniform(-2, 2), record the query node response.
        t = _randint(rng, 0, max_rounds)
        counts = [0] * N
        sums = [0.0] * N
        sqs = [0.0] * N
        for _ in range(t):
            node_idx = _randint(rng, 0, N)
            value = float(_randint(rng, 0, 1 << 20)) / float(1 << 20) * 4.0 - 2.0
            interv = sample_interventional(
                sem, rng, sem.nodes[node_idx], value, n=1
            )[0]
            response = float(interv[sem.nodes[-1]])
            counts[node_idx] += 1
            sums[node_idx] += response
            sqs[node_idx] += response * response

        # Oracle: round-robin (fewest counts wins); ties broken by deeper
        # node index.
        min_count = min(counts)
        candidates = [i for i in range(N) if counts[i] == min_count]
        oracle_choice = max(candidates)

        features = torch.zeros(N, H, dtype=torch.float32)
        for i in range(N):
            features[i, 0] = float(counts[i])
            if counts[i] > 0:
                features[i, 1] = sums[i] / counts[i]
                mean = sums[i] / counts[i]
                var = max(0.0, sqs[i] / counts[i] - mean * mean)
                features[i, 2] = var ** 0.5
            # Remaining slots: positional encoding (depth index, normalised).
            if H > 3:
                features[i, 3] = float(i) / max(1, N - 1)

        metadata = {
            "num_nodes": N,
            "history_dim": H,
            "rounds_played": int(t),
            "counts": counts,
            "oracle_choice": int(oracle_choice),
        }
        return features, int(oracle_choice), metadata


# ---------------------------------------------------------------------------
# CausalSpuriousCorrelationAdapter
# ---------------------------------------------------------------------------


class CausalSpuriousCorrelationAdapter(_BaseSyntheticAdapter):
    """Binary outcome with a shortcut feature in the training distribution
    whose correlation is randomised in val/test.

    Observation: float tensor of shape ``[feature_dim]``. Feature 0 is
    correlated with the target with strength ``train_confound_strength``
    on the train split and ``val_confound_strength`` on val/test. The
    remaining features are weak class-conditional signals plus noise.

    Target: binary class ``y``.
    """

    DEFAULT_SIZES = {"train": 4096, "val": 1024, "test": 1024}

    def _generator_cfg(self) -> dict[str, Any]:
        cfg = dict(self.node_spec.get("generator") or {})
        cfg.setdefault("feature_dim", 8)
        cfg.setdefault("train_confound_strength", 0.95)
        cfg.setdefault("val_confound_strength", 0.5)
        cfg.setdefault("signal_strength", 0.5)
        cfg.setdefault("noise_std", 0.5)
        if int(cfg["feature_dim"]) < 2:
            raise ValueError("generator.feature_dim must be >= 2")
        for key in ("train_confound_strength", "val_confound_strength"):
            v = float(cfg[key])
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"generator.{key} must be in [0, 1]")
        if float(cfg["noise_std"]) < 0:
            raise ValueError("generator.noise_std must be >= 0")
        return cfg

    def _make_sample(
        self, rng: torch.Generator, split: str, index: int
    ) -> tuple[torch.Tensor, int, dict]:
        cfg = self._generator_cfg()
        D = int(cfg["feature_dim"])
        train_p = float(cfg["train_confound_strength"])
        val_p = float(cfg["val_confound_strength"])
        signal = float(cfg["signal_strength"])
        noise_std = float(cfg["noise_std"])
        confound = train_p if split == "train" else val_p

        y = _randint(rng, 0, 2)
        u = float(_randint(rng, 0, 1 << 20)) / float(1 << 20)
        # Feature 0 = shortcut: equals y with probability confound, else 1-y.
        feature_0 = float(y) if u < confound else float(1 - y)

        # Remaining features: weak class-conditional signal in feature 1,
        # noise elsewhere.
        features = torch.randn(D, generator=rng) * noise_std
        features[0] = feature_0
        if D >= 2:
            features[1] = features[1] + signal * (1.0 if y == 1 else -1.0)

        metadata = {
            "true_class": int(y),
            "feature_dim": D,
            "split": split,
            "confound_strength_used": confound,
            "shortcut_feature_value": float(feature_0),
        }
        return features, int(y), metadata


__all__ = [
    "CausalInterventionAdapter",
    "CausalConfounderAdapter",
    "CausalCounterfactualAdapter",
    "CausalExperimentDesignAdapter",
    "CausalSpuriousCorrelationAdapter",
]
