"""Tabular reinforcement learning on subset-acquisition MDPs.

States are subsets S of source nodes (bit masks); actions add a node or STOP.
Implements exact dynamic programming (the optimum), Q-learning, SARSA(λ) with
eligibility traces, and Monte-Carlo exploring starts ("Environment Learning:
Exploring Starts") — all on the same :class:`~creation.drl.envs.StarTraversalEnv`.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, FrozenSet, Tuple

import numpy as np

from .envs import StarTraversalEnv


def exact_optimum(env: StarTraversalEnv) -> Dict[str, object]:
    """V*(∅) by enumerating subsets: rewards telescope, so the optimal return is
    max_{|S| ≤ max_steps} [L(∅) − L(S) − w Σ c]."""
    best, best_set, values = -np.inf, frozenset(), {}
    for k in range(0, env.max_steps + 1):
        for S in combinations(range(env.n), k):
            S = frozenset(S)
            v = env.objective(S)
            values[S] = v
            if v > best + 1e-12:
                best, best_set = v, S
    return {"value": float(best), "set": tuple(sorted(best_set)), "n_subsets": len(values)}


def greedy_policy(env: StarTraversalEnv) -> Dict[str, object]:
    """Myopic baseline: always take the best immediate reward, stop when none is positive."""
    obs, mask = env.reset()
    total = 0.0
    while True:
        best_a, best_r = env.n, 0.0
        for a in range(env.n):
            if mask[a]:
                r = env.L(env.S) - env.L(env.S | {a}) - env.w * env.costs[a]
                if r > best_r:
                    best_a, best_r = a, r
        obs, r, done, info = env.step(best_a)
        mask = info["mask"]
        total += r
        if done:
            return {"return": total, "set": info["set"]}


def _key(S: FrozenSet[int]) -> int:
    return sum(1 << i for i in S)


class TabularAgent:
    def __init__(self, env: StarTraversalEnv, alpha: float = 0.2, gamma: float = 1.0, eps: float = 0.2, seed: int = 0):
        self.env, self.alpha, self.gamma, self.eps = env, alpha, gamma, eps
        self.Q: Dict[Tuple[int, int], float] = {}
        self.rng = np.random.default_rng(seed)

    def q(self, S, a):
        return self.Q.get((_key(S), a), 0.0)

    def policy(self, S, mask, eps):
        valid = np.where(mask)[0]
        if self.rng.random() < eps:
            return int(self.rng.choice(valid))
        vals = [self.q(S, a) for a in valid]
        return int(valid[int(np.argmax(vals))])

    def greedy_return(self) -> Dict[str, object]:
        env = self.env
        _obs, mask = env.reset()
        total = 0.0
        for _ in range(env.n + 2):
            a = self.policy(env.S, mask, 0.0)
            _obs, r, done, info = env.step(a)
            mask = info["mask"]
            total += r
            if done:
                break
        return {"return": total, "set": info["set"]}


class QLearning(TabularAgent):
    def train(self, episodes: int, eval_every: int = 50):
        curve = []
        for ep in range(1, episodes + 1):
            eps = max(0.02, self.eps * (1 - ep / episodes))
            _obs, mask = self.env.reset()
            while True:
                S = self.env.S
                a = self.policy(S, mask, eps)
                _obs, r, done, info = self.env.step(a)
                mask = info["mask"]
                target = r if done else r + self.gamma * max(self.q(self.env.S, b) for b in np.where(mask)[0])
                k = (_key(S), a)
                self.Q[k] = self.Q.get(k, 0.0) + self.alpha * (target - self.Q.get(k, 0.0))
                if done:
                    break
            if ep % eval_every == 0:
                curve.append(self.greedy_return()["return"])
        return curve


class SarsaLambda(TabularAgent):
    def __init__(self, env, lam: float = 0.8, **kw):
        super().__init__(env, **kw)
        self.lam = lam

    def train(self, episodes: int, eval_every: int = 50):
        curve = []
        for ep in range(1, episodes + 1):
            eps = max(0.02, self.eps * (1 - ep / episodes))
            E: Dict[Tuple[int, int], float] = {}
            _obs, mask = self.env.reset()
            S = self.env.S
            a = self.policy(S, mask, eps)
            while True:
                _obs, r, done, info = self.env.step(a)
                mask = info["mask"]
                S2 = self.env.S
                if done:
                    delta = r - self.q(S, a)
                else:
                    a2 = self.policy(S2, mask, eps)
                    delta = r + self.gamma * self.q(S2, a2) - self.q(S, a)
                k = (_key(S), a)
                E[k] = E.get(k, 0.0) + 1.0
                for key in list(E):
                    self.Q[key] = self.Q.get(key, 0.0) + self.alpha * delta * E[key]
                    E[key] *= self.gamma * self.lam
                if done:
                    break
                S, a = S2, a2
            if ep % eval_every == 0:
                curve.append(self.greedy_return()["return"])
        return curve


class MonteCarloES(TabularAgent):
    """First-visit Monte-Carlo control with exploring starts (random start state and action)."""

    def train(self, episodes: int, eval_every: int = 50):
        counts: Dict[Tuple[int, int], int] = {}
        curve = []
        env = self.env
        for ep in range(1, episodes + 1):
            k0 = int(self.rng.integers(0, env.max_steps))
            start = frozenset(self.rng.choice(env.n, size=k0, replace=False).tolist()) if k0 else frozenset()
            env.reset()
            env.S, env.t = start, len(start)
            mask = env._mask()
            a = int(self.rng.choice(np.where(mask)[0]))
            traj = []
            while True:
                S = env.S
                _obs, r, done, info = env.step(a)
                traj.append((S, a, r))
                mask = info["mask"]
                if done:
                    break
                a = self.policy(env.S, mask, 0.0)
            G = 0.0
            seen = set()
            for S, a, r in reversed(traj):
                G = r + self.gamma * G
                k = (_key(S), a)
                if k in seen:
                    continue
                seen.add(k)
                counts[k] = counts.get(k, 0) + 1
                self.Q[k] = self.Q.get(k, 0.0) + (G - self.Q.get(k, 0.0)) / counts[k]
            if ep % eval_every == 0:
                curve.append(self.greedy_return()["return"])
        return curve
