"""Search procedures driven by learning agents.

* :func:`stacking_oracle` – optimal convex weights on the hypersimplex (projected
  gradient); the reference point for HypersimplecticDRL
* lens construction ("Lens construction occurs by layer-after-layer assembly
  of a convolutional neural network according to a trained reinforcement
  learning agent that steers the type and specification and depth of each
  layer") — the AlphaChip analogy: layers are *placed* one after another by an
  autoregressive policy trained with REINFORCE; compared with the documents'
  greedy feature-identifier selection and with random search
* :class:`UCBConfigurator` – the Third Preliminary Algorithm's RL configuror that
  chooses loss-configurations / hyper-parameters of a lower-order learner
"""
from __future__ import annotations

import itertools
import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..autodiff import Tensor
from ..autodiff import functional as F
from ..nn import Linear, Module, Parameter
from ..optim import make_optimizer


# --------------------------------------------------------------------------
# hypersimplex stacking
# --------------------------------------------------------------------------
def project_simplex(v: np.ndarray, total: float = 1.0) -> np.ndarray:
    """Euclidean projection onto {w ≥ 0, Σ w = total} (Duchi et al. 2008)."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - total
    ind = np.arange(1, len(v) + 1)
    cond = u - css / ind > 0
    rho = ind[cond][-1]
    theta = css[cond][-1] / rho
    return np.maximum(v - theta, 0.0)


def stacking_oracle(preds: np.ndarray, target: np.ndarray, steps: int = 3000, lr: float = 0.5) -> Dict[str, object]:
    """argmin_{w ∈ Δ} ||Σ_k w_k P_k − Y||² by projected gradient descent."""
    K = len(preds)
    P = preds.reshape(K, -1).astype(np.float64)
    y = target.reshape(-1).astype(np.float64)
    G = P @ P.T
    b = P @ y
    den = float(y @ y)
    w = np.full(K, 1.0 / K)
    L = np.linalg.eigvalsh(G).max()
    for _ in range(steps):
        grad = G @ w - b
        w = project_simplex(w - grad / L)
    loss = float((w @ G @ w - 2 * w @ b + den) / den)
    return {"weights": w, "loss": loss}


# --------------------------------------------------------------------------
# lens construction by sequential placement
# --------------------------------------------------------------------------
class LayerSpace:
    """Discrete design space: each layer chooses a kernel size K and an
    out-channel count C_o (and implicitly a stride of 2 for down-sampling)."""

    def __init__(self, kernels: Sequence[int] = (1, 3, 5), channels: Sequence[int] = (4, 8, 16), max_layers: int = 3,
                 allow_stop: bool = True):
        self.kernels, self.channels = list(kernels), list(channels)
        self.options = [(k, c) for k in self.kernels for c in self.channels]
        self.max_layers = max_layers
        self.allow_stop = allow_stop
        self.n_options = len(self.options) + (1 if allow_stop else 0)

    def decode(self, choices: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
        arch = []
        for c in choices:
            if c >= len(self.options):
                break
            arch.append(self.options[c])
        return tuple(arch)

    def size(self) -> int:
        n = len(self.options)
        return sum(n ** k for k in range(1, self.max_layers + 1))


class PlacementPolicy(Module):
    """Autoregressive policy π(a_t | a_<t): logits_t = W_t · onehot(a_{t−1}) + b_t."""

    def __init__(self, space: LayerSpace, rng=None):
        super().__init__()
        self.space = space
        n = space.n_options
        self.heads = [Linear(n + 1, n, rng=rng, gain=0.1) for _ in range(space.max_layers)]

    def logits(self, t: int, prev: int):
        x = np.zeros((1, self.space.n_options + 1), dtype=np.float32)
        x[0, prev if prev >= 0 else self.space.n_options] = 1.0
        lg = self.heads[t](Tensor(x))
        if t == 0 and self.space.allow_stop:  # the first layer is mandatory
            mask = np.zeros((1, self.space.n_options), dtype=np.float32)
            mask[0, -1] = -1e9
            lg = F.add(lg, Tensor(mask))
        return lg


class ReinforceController:
    def __init__(self, space: LayerSpace, lr: float = 0.05, seed: int = 0, entropy: float = 0.01):
        self.space = space
        self.rng = np.random.default_rng(seed)
        self.policy = PlacementPolicy(space, rng=self.rng)
        self.opt = make_optimizer("adam", self.policy.parameters(), lr)
        self.baseline = None
        self.entropy = entropy

    def sample(self) -> Tuple[List[int], List[float]]:
        choices, prev = [], -1
        for t in range(self.space.max_layers):
            lg = self.policy.logits(t, prev).data[0]
            p = np.exp(lg - lg.max())
            p /= p.sum()
            a = int(self.rng.choice(len(p), p=p))
            choices.append(a)
            if a >= len(self.space.options):
                break
            prev = a
        return choices, []

    def update(self, choices: List[int], reward: float) -> None:
        self.baseline = reward if self.baseline is None else 0.8 * self.baseline + 0.2 * reward
        adv = reward - self.baseline
        total, ent, prev = None, None, -1
        for t, a in enumerate(choices):
            logp = F.log_softmax(self.policy.logits(t, prev), axis=-1)
            term = F.mul(logp[0, a], -adv)
            probs = F.exp(logp)
            h = F.neg(F.sum(F.mul(probs, logp)))
            total = term if total is None else F.add(total, term)
            ent = h if ent is None else F.add(ent, h)
            prev = a
        loss = F.sub(total, F.mul(self.entropy, ent))
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

    def greedy(self) -> List[int]:
        choices, prev = [], -1
        for t in range(self.space.max_layers):
            a = int(np.argmax(self.policy.logits(t, prev).data[0]))
            choices.append(a)
            if a >= len(self.space.options):
                break
            prev = a
        return choices


class CachedEvaluator:
    """Memoises architecture evaluations (identical placements are not retrained)."""

    def __init__(self, fn: Callable[[Tuple[Tuple[int, int], ...]], float]):
        self.fn = fn
        self.cache: Dict[Tuple, float] = {}
        self.calls = 0
        self.log: List[Tuple[Tuple, float]] = []

    def __call__(self, arch) -> float:
        if arch not in self.cache:
            self.cache[arch] = float(self.fn(arch))
            self.calls += 1
        self.log.append((arch, self.cache[arch]))
        return self.cache[arch]


def greedy_construction(space: LayerSpace, evaluate: CachedEvaluator) -> Dict[str, object]:
    """The documents' algorithm: choose (K, C_o) of layer 1 by loss minimisation,
    freeze it, then choose layer 2, … stop when a further layer does not help."""
    arch, best = (), np.inf
    trace = []
    for _layer in range(space.max_layers):
        candidates = [(arch + (opt,), evaluate(arch + (opt,))) for opt in space.options]
        cand_arch, cand_loss = min(candidates, key=lambda t: t[1])
        trace.append({"layer": len(arch) + 1, "best": cand_arch, "loss": cand_loss})
        if cand_loss < best:
            arch, best = cand_arch, cand_loss
        else:
            break
    return {"arch": arch, "loss": best, "trace": trace, "evaluations": evaluate.calls}


def random_search(space: LayerSpace, evaluate: CachedEvaluator, budget: int, seed: int = 0) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    best_arch, best = None, np.inf
    curve = []
    for _ in range(budget):
        depth = int(rng.integers(1, space.max_layers + 1))
        arch = tuple(space.options[int(i)] for i in rng.integers(len(space.options), size=depth))
        loss = evaluate(arch)
        if loss < best:
            best_arch, best = arch, loss
        curve.append(best)
    return {"arch": best_arch, "loss": best, "curve": curve}


def reinforce_search(space: LayerSpace, evaluate: CachedEvaluator, budget: int, seed: int = 0,
                     lr: float = 0.08) -> Dict[str, object]:
    ctl = ReinforceController(space, lr=lr, seed=seed)
    best_arch, best = None, np.inf
    curve, rewards = [], []
    for _ in range(budget):
        choices, _ = ctl.sample()
        arch = space.decode(choices)
        if not arch:
            continue
        loss = evaluate(arch)
        reward = -math.log(max(loss, 1e-8))
        ctl.update(choices, reward)
        rewards.append(reward)
        if loss < best:
            best_arch, best = arch, loss
        curve.append(best)
    final = space.decode(ctl.greedy())
    return {"arch": best_arch, "loss": best, "curve": curve, "rewards": rewards,
            "greedy_policy_arch": final, "greedy_policy_loss": evaluate(final) if final else None}


# --------------------------------------------------------------------------
# hyper-parametric configuror (Third Preliminary Algorithm)
# --------------------------------------------------------------------------
class UCBConfigurator:
    """UCB1 over a finite set of configurations of a lower-order learner."""

    def __init__(self, configs: List[Dict], c: float = 0.5, seed: int = 0):
        self.configs = configs
        self.c = c
        self.n = np.zeros(len(configs))
        self.mean = np.zeros(len(configs))
        self.rng = np.random.default_rng(seed)
        self.history: List[Tuple[int, float]] = []

    def select(self) -> int:
        untried = np.where(self.n == 0)[0]
        if len(untried):
            return int(untried[0])
        t = self.n.sum()
        ucb = self.mean + self.c * np.sqrt(2 * np.log(t) / self.n)
        return int(np.argmax(ucb))

    def update(self, i: int, reward: float) -> None:
        self.n[i] += 1
        self.mean[i] += (reward - self.mean[i]) / self.n[i]
        self.history.append((i, reward))

    def run(self, evaluate: Callable[[Dict], float], rounds: int) -> Dict[str, object]:
        for _ in range(rounds):
            i = self.select()
            self.update(i, float(evaluate(self.configs[i])))
        best = int(np.argmax(self.mean))
        return {"best": self.configs[best], "best_index": best, "means": self.mean.tolist(),
                "counts": self.n.tolist(), "history": self.history}
