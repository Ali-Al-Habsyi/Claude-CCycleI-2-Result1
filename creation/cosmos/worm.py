"""WormPropagation and StarPropagation.

"The Worm is a Brownian particle.  Try all permutations of the worm … if the
worm goes through the graph as A → B → C → B → C → A, backpropagate as
A ← B ← C ← B ← C ← A.  This is to maintain the chain f1 ∘ f2 ∘ f3 ∘ f4 ∘ f5."

A worm is a random walk on the cosmos graph.  Walking forward, the worm
updates the state of every unobserved node it visits (a Gauss–Seidel update
x_v ← (1−ω) x_v + ω F_v(x)); observed nodes are passed through unchanged.  The
loss is measured on the target nodes after the walk and back-propagated
through the walk in reverse order (exact BPTT of the unrolled computation).

Hyper-parameters (as in the documents): worm length (finite or ∞, i.e. until
convergence), loops allowed (random walk) or loopless (self-avoiding walk,
"finite loopless wormpropagation is sampling neural networks"), number of
worms (multi-worm), damping.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .model import ACT, DLCosmos


def sample_worm(cosmos: DLCosmos, length: int, rng: np.random.Generator, loops: bool = True,
                start: Optional[str] = None, must_visit: Optional[Sequence[str]] = None) -> List[str]:
    """A Brownian worm on the graph.  ``loops=False`` gives a self-avoiding walk."""
    nodes = cosmos.nodes
    cur = start if start is not None else nodes[rng.integers(len(nodes))]
    worm = [cur]
    visited = {cur}
    while len(worm) < length:
        nbrs = cosmos.out_nb[cur]
        if not loops:
            nbrs = [n for n in nbrs if n not in visited]
        if not nbrs:
            break
        cur = nbrs[rng.integers(len(nbrs))]
        worm.append(cur)
        visited.add(cur)
    if must_visit:
        for v in must_visit:
            if v not in visited:
                worm.append(v)
                visited.add(v)
    return worm


def worm_forward_backward(cosmos: DLCosmos, obs: Dict[str, np.ndarray], U: Sequence[str],
                          targets: Dict[str, np.ndarray], worm: Sequence[str], X0=None, damping: float = 1.0,
                          compute_grads: bool = True):
    """Run the worm forward (updating unobserved visited nodes) and back-propagate
    through it in reverse order.  Returns (loss, grads, final state, n_updates)."""
    X = cosmos.init_state(obs, U, X0)
    Uset = set(U)
    tape = []
    for v in worm:
        if v not in Uset:
            continue
        snapshot = dict(X)
        pre = cosmos.preact(X, v)
        val = ACT[cosmos.act[v]][0](pre)
        X[v] = (1.0 - damping) * X[v] + damping * val
        tape.append((v, snapshot, pre, val))
    loss, gL = cosmos.loss(X, targets)
    if not compute_grads:
        return loss, None, X, len(tape)
    lam = {u: gL.get(u, np.zeros_like(X[u])) for u in U}
    grads = cosmos.zero_grads()
    for v, snap, pre, val in reversed(tape):
        g = lam[v]
        delta = damping * g * cosmos._dact(v, pre, val)
        for u in cosmos.in_nb[v]:
            cols = cosmos.cols[(u, v)]
            dcols = delta[:, cols]
            grads["W"][(u, v)] = grads["W"].get((u, v), 0.0) + snap[u].T @ dcols
            if u in Uset:
                lam[u] = lam[u] + dcols @ cosmos.W[(u, v)].data.T
        grads["b"][v] = grads["b"].get(v, 0.0) + delta.sum(axis=0)
        lam[v] = (1.0 - damping) * g
    return loss, grads, X, len(tape)


def sweep_worm(U: Sequence[str], sweeps: int, rng: Optional[np.random.Generator] = None) -> List[str]:
    """Deterministic (or shuffled) Gauss–Seidel sweeps over U as one long worm."""
    worm = []
    for _ in range(sweeps):
        order = list(U)
        if rng is not None:
            rng.shuffle(order)
        worm += order
    return worm


def multi_worm_gradient(cosmos: DLCosmos, obs, U, targets, n_worms: int, length: int, rng: np.random.Generator,
                        loops: bool = True, damping: float = 1.0, X0=None):
    """Average gradients of several independently sampled worms."""
    total = cosmos.zero_grads()
    losses, updates = [], []
    for _ in range(n_worms):
        worm = sample_worm(cosmos, length, rng, loops=loops)
        # make sure every unobserved target is updated at least once at the end of the worm
        worm = worm + [t for t in targets if t not in worm[-len(U):]]
        loss, g, _X, n_up = worm_forward_backward(cosmos, obs, U, targets, worm, X0=X0, damping=damping)
        losses.append(loss)
        updates.append(n_up)
        for k in ("W", "b"):
            for key, val in g[k].items():
                total[k][key] = total[k].get(key, 0.0) + val / n_worms
    return float(np.mean(losses)), total, {"updates_mean": float(np.mean(updates))}


def worm_solve(cosmos: DLCosmos, obs, U, rng: np.random.Generator, max_sweeps: int = 300, tol: float = 1e-6,
               damping: float = 1.0, X0=None):
    """∞-length worm: random sweeps until the fixed point is reached."""
    X = cosmos.init_state(obs, U, X0)
    res, sweeps = np.inf, 0
    for sweeps in range(1, max_sweeps + 1):
        res = 0.0
        order = list(U)
        rng.shuffle(order)
        for v in order:
            new = cosmos.F(X, v)
            res = max(res, float(np.sqrt(np.mean((new - X[v]) ** 2))))
            X[v] = (1.0 - damping) * X[v] + damping * new
        if res < tol or not np.isfinite(res):
            break
    return X, {"sweeps": sweeps, "residual": res, "converged": bool(res < tol)}


def star_propagation_step(cosmos: DLCosmos, obs: Dict[str, np.ndarray], latent: Sequence[str],
                          rng: np.random.Generator, worm_sweeps: int = 30, damping: float = 1.0, relax_steps: int = 10):
    """Algorithm 2 (StarPropagation): impute the latent interlink nodes by worm
    propagation from the observed data nodes, relax them on the consistency
    energy (``relax_steps`` > 0; without it the links into latent nodes get no
    gradient), then return the consistency loss/gradient over all nodes (to be
    applied by SGD)."""
    X, info = worm_solve(cosmos, obs, list(latent), rng, max_sweeps=worm_sweeps, damping=damping)
    if relax_steps > 0:
        X, energies = cosmos.relax_latents(X, latent, steps=relax_steps)
        info = {**info, "energy_before": energies[0], "energy_after": energies[-1]}
    loss, grads = cosmos.consistency(X)
    return loss, grads, X, info
