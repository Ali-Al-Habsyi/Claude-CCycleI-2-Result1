"""Environments for the DRL components of the documents.

* :class:`StarTraversalEnv` – [WalkerDRL]/[NavigatorDRL] over a DL-StarSystem:
  the agent hops over data nodes and integrates them to infer D_T.  Rewards
  follow the "simplest loss-configuration" r̂_i = L_{s_{i−1}} − L_{s_i} (minus
  the acquisition cost of the node; "gain in sum of existing trade-offs by
  lowering movement capacity for higher observation capacity").
* :class:`HypersimplexEnv` – [HypersimplecticDRL]: the state is a point of the
  scaled hypersimplex {w ≥ 0, Σ w = L} weighting K inference avenues
  ("permutative integration configurations"); actions shrink / expand /
  fluctuate the hypersimplex; reward = loss reduction.
* :class:`ExpansionEnv` – [OOE] + [CompletionExpansionDRL]: grow a cluster
  system from a pool of candidate data-environment nodes.
"""
from __future__ import annotations

from typing import Callable, Dict, FrozenSet, Optional, Sequence

import numpy as np

LOSS_CONFIGS = ("improvement", "negated", "terminal", "shaped")


class StarTraversalEnv:
    def __init__(self, loss_fn: Callable[[FrozenSet[int]], float], n_sources: int, costs: Sequence[float],
                 cost_weight: float = 0.1, max_steps: Optional[int] = None, loss_config: str = "improvement",
                 shaping: float = 0.5, start: Optional[FrozenSet[int]] = None):
        self.loss_fn = loss_fn
        self.n = n_sources
        self.costs = np.asarray(costs, dtype=np.float64)
        self.w = cost_weight
        self.max_steps = max_steps or n_sources
        if loss_config not in LOSS_CONFIGS:
            raise ValueError(loss_config)
        self.loss_config = loss_config
        self.shaping = shaping
        self.start = frozenset(start or ())
        self.obs_dim = n_sources + 3
        self.n_actions = n_sources + 1
        self._cache: Dict[FrozenSet[int], float] = {}

    def L(self, S: FrozenSet[int]) -> float:
        if S not in self._cache:
            self._cache[S] = float(self.loss_fn(S))
        return self._cache[S]

    def objective(self, S: FrozenSet[int]) -> float:
        """Total return of ending in S from the empty set: L(∅) − L(S) − w Σ_{i∈S} c_i."""
        return self.L(frozenset()) - self.L(S) - self.w * float(sum(self.costs[i] for i in S))

    def _obs(self):
        m = np.zeros(self.n, dtype=np.float32)
        m[list(self.S)] = 1.0
        return np.concatenate([m, [self.L(self.S), len(self.S) / self.n, self.t / self.max_steps]]).astype(np.float32)

    def _mask(self):
        mask = np.ones(self.n_actions, dtype=bool)
        mask[list(self.S)] = False
        if self.t >= self.max_steps:
            mask[: self.n] = False
        return mask

    def reset(self):
        self.S = frozenset(self.start)
        self.t = 0
        return self._obs(), self._mask()

    def step(self, a: int):
        if a == self.n or self.t >= self.max_steps:
            r = 0.0
            if self.loss_config == "terminal":
                r = self.objective(self.S)
            done = True
        else:
            prev = self.L(self.S)
            self.S = self.S | {a}
            self.t += 1
            gain = prev - self.L(self.S) - self.w * self.costs[a]
            if self.loss_config == "improvement":
                r = gain  # r̃_i = −r̂_i = L_{s_{i−1}} − L_{s_i} (minus cost)
            elif self.loss_config == "negated":
                r = -gain  # r̂_i = L_{s_i} − L_{s_{i−1}}: the raw loss increase (a wrong-signed configuration)
            elif self.loss_config == "terminal":
                r = 0.0
            else:  # shaped: mix immediate improvement with a terminal objective
                r = self.shaping * gain
            done = False
        info = {"mask": self._mask(), "set": tuple(sorted(self.S)), "loss": self.L(self.S)}
        if done and self.loss_config == "shaped":
            r += (1 - self.shaping) * self.objective(self.S)
        return self._obs(), float(r), done, info


class HypersimplexEnv:
    def __init__(self, preds: np.ndarray, target: np.ndarray, L: float = 1.0, step: float = 0.1, max_steps: int = 40,
                 seed: int = 0, fluctuation: float = 0.05, allow_stop: bool = True):
        """``preds`` has shape (K, n, d): K inference avenues evaluated on a validation set.

        With ``allow_stop=False`` the last action is a no-op ("stay") and every
        episode runs for ``max_steps`` steps."""
        self.allow_stop = allow_stop
        self.P = preds.astype(np.float64)
        self.Y = target.astype(np.float64)
        self.K = len(preds)
        self.Lsum, self.step_size, self.max_steps = L, step, max_steps
        self.rng = np.random.default_rng(seed)
        self.fluct = fluctuation
        self.den = float(np.sum(self.Y ** 2))
        self.single = np.array([self._loss_of(np.eye(self.K)[k] * L) for k in range(self.K)])
        self.n_actions = 2 * self.K + 2
        self.obs_dim = 2 * self.K + 2

    def _loss_of(self, w: np.ndarray) -> float:
        mix = np.tensordot(w / self.Lsum, self.P, axes=1)
        return float(np.sum((mix - self.Y) ** 2) / self.den)

    def _obs(self):
        return np.concatenate([self.w / self.Lsum, self.single, [self.loss, self.t / self.max_steps]]).astype(np.float32)

    def reset(self):
        self.w = np.full(self.K, self.Lsum / self.K)
        self.loss = self._loss_of(self.w)
        self.t = 0
        return self._obs(), np.ones(self.n_actions, dtype=bool)

    def step(self, a: int):
        self.t += 1
        done = False
        if (a == self.n_actions - 1 and self.allow_stop) or self.t >= self.max_steps:
            done = True
            r = 0.0
        elif a == self.n_actions - 1:  # stay
            r = 0.0
        else:
            w = self.w.copy()
            if a < self.K:  # expand along vertex a
                w = (1 - self.step_size) * w
                w[a] += self.step_size * self.Lsum
            elif a < 2 * self.K:  # shrink along vertex a, redistribute to the others
                k = a - self.K
                take = min(w[k], self.step_size * self.Lsum)
                w[k] -= take
                others = np.arange(self.K) != k
                w[others] += take * (w[others] + 1e-9) / (w[others].sum() + 1e-9 * others.sum())
            else:  # fluctuation of the hypersimplex
                w = np.clip(w + self.rng.normal(size=self.K) * self.fluct * self.Lsum, 0, None)
                w = w / w.sum() * self.Lsum
            new_loss = self._loss_of(w)
            r = self.loss - new_loss
            self.w, self.loss = w, new_loss
        return self._obs(), float(r), done, {"mask": np.ones(self.n_actions, dtype=bool), "loss": self.loss,
                                             "weights": self.w / self.Lsum}


class ExpansionEnv:
    """Sequentially add candidate data nodes to the system (budgeted)."""

    def __init__(self, loss_fn: Callable[[FrozenSet[int]], float], single_losses: np.ndarray,
                 redundancy: np.ndarray, costs: Sequence[float], cost_weight: float = 0.02, budget: int = 4):
        self.loss_fn = loss_fn
        self.single = np.asarray(single_losses, dtype=np.float32)
        self.R = np.asarray(redundancy, dtype=np.float32)
        self.n = len(single_losses)
        self.costs = np.asarray(costs, dtype=np.float64)
        self.w = cost_weight
        self.budget = budget
        self.obs_dim = 3 * self.n + 2
        self.n_actions = self.n + 1
        self._cache: Dict[FrozenSet[int], float] = {}

    def L(self, S):
        if S not in self._cache:
            self._cache[S] = float(self.loss_fn(S))
        return self._cache[S]

    def _obs(self):
        m = np.zeros(self.n, dtype=np.float32)
        m[list(self.S)] = 1
        red = self.R[list(self.S)].max(0) if self.S else np.zeros(self.n, dtype=np.float32)
        return np.concatenate([m, self.single, red, [self.L(self.S), len(self.S) / self.budget]]).astype(np.float32)

    def _mask(self):
        mask = np.ones(self.n_actions, dtype=bool)
        mask[list(self.S)] = False
        if len(self.S) >= self.budget:
            mask[: self.n] = False
        return mask

    def reset(self):
        self.S = frozenset()
        return self._obs(), self._mask()

    def step(self, a):
        if a == self.n or len(self.S) >= self.budget:
            return self._obs(), 0.0, True, {"mask": self._mask(), "set": tuple(sorted(self.S)), "loss": self.L(self.S)}
        prev = self.L(self.S)
        self.S = self.S | {a}
        r = prev - self.L(self.S) - self.w * self.costs[a]
        return self._obs(), float(r), False, {"mask": self._mask(), "set": tuple(sorted(self.S)), "loss": self.L(self.S)}
