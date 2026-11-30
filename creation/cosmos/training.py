"""Training the DLCosmos with every method described in the documents.

methods:
  ``implicit``     exact gradient through the fixed point (adjoint InnerConvergence);
                   falls back to WormPropagation when the fixed point is not reached
                   ("exact parameter calculation, with WormPropagation as constant
                   back-up for when things go wrong")
  ``worm``         multi-worm BPTT with finite worms (looped or loopless)
  ``unrolled``     BPTT through K full Gauss–Seidel sweeps (a deterministic worm)
  ``starprop``     StarPropagation: impute latent nodes by worms, relax them on the
                   consistency energy, SGD on consistency
  ``consistency``  all-towards-one regression of every node on its neighbours
                   (all data observed; latent nodes imputed by the fixed point and
                   energy-relaxed, see :meth:`DLCosmos.relax_latents`)

Every training step draws a random observation mask over the data nodes, so
every link — into observed and unobserved nodes alike — receives gradient.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..optim import clip_grad_norm, make_optimizer
from .model import DLCosmos
from .worm import multi_worm_gradient, star_propagation_step, sweep_worm, worm_forward_backward, worm_solve


class CosmosTrainer:
    def __init__(self, cosmos: DLCosmos, data: Dict[str, Dict[str, np.ndarray]], data_nodes: Sequence[str],
                 latent_nodes: Sequence[str] = (), terminals: Optional[Dict[str, str]] = None,
                 optimizer: str = "adam", lr: float = 3e-3, weight_decay: float = 0.0, seed: int = 0,
                 kappa: Optional[float] = None):
        self.cosmos = cosmos
        self.data = data
        self.data_nodes = list(data_nodes)
        self.latent_nodes = list(latent_nodes)
        self.terminals = dict(terminals or {})
        self.rng = np.random.default_rng(seed)
        self.params = cosmos.parameters()
        self.opt = make_optimizer(optimizer, self.params, lr, weight_decay=weight_decay)
        self.kappa = kappa
        self.fallbacks = 0
        self.n_train = len(next(iter(next(iter(data.values())).values())))

    # ------------------------------------------------------------ tasks
    def make_task(self, idx: np.ndarray, observed: Sequence[str], split: str):
        observed = list(observed)
        obs = {}
        for d in observed:
            obs[d] = self.data[d][split][idx]
            if d in self.terminals:
                obs[self.terminals[d]] = self.data[self.terminals[d]][split][idx]
        U = [v for v in self.cosmos.nodes if v not in obs]
        targets = {d: self.data[d][split][idx] for d in self.data_nodes if d not in obs}
        for d, t in self.terminals.items():
            if d not in obs:
                targets[t] = self.data[t][split][idx]
        return obs, U, targets

    def sample_task(self, batch: int, split: str = "train", n_observed: Optional[int] = None):
        n = len(self.data[self.data_nodes[0]][split])
        idx = self.rng.choice(n, size=batch, replace=False)
        k = n_observed if n_observed is not None else int(self.rng.integers(1, len(self.data_nodes)))
        observed = list(self.rng.choice(self.data_nodes, size=k, replace=False))
        return self.make_task(idx, observed, split)

    # -------------------------------------------------------- gradients
    def gradient(self, method: str, obs, U, targets, cfg: Dict):
        c = self.cosmos
        if method == "implicit":
            L, g, X, info = c.implicit_gradient(obs, U, targets, tol=cfg.get("tol", 1e-6),
                                                max_iter=cfg.get("max_iter", 200), damping=cfg.get("damping", 1.0))
            if info["converged"] and np.isfinite(info["adjoint_residual"]) and info["adjoint_residual"] < 1e-3:
                return L, g, info
            self.fallbacks += 1
            method = "worm"
        if method == "worm":
            L, g, info = multi_worm_gradient(c, obs, U, targets, cfg.get("n_worms", 4), cfg.get("length", 24),
                                             self.rng, loops=cfg.get("loops", True), damping=cfg.get("damping", 1.0))
            return L, g, info
        if method == "unrolled":
            worm = sweep_worm(U, cfg.get("sweeps", 8), self.rng if cfg.get("shuffle", True) else None)
            L, g, _X, n = worm_forward_backward(c, obs, U, targets, worm, damping=cfg.get("damping", 1.0))
            return L, g, {"updates": n}
        if method in ("starprop", "consistency"):
            full = {d: v for d, v in obs.items()}
            for t, val in targets.items():
                full[t] = val
            latent = [v for v in c.nodes if v not in full]
            if method == "starprop":
                L, g, _X, info = star_propagation_step(c, full, latent, self.rng, worm_sweeps=cfg.get("sweeps", 30),
                                                       relax_steps=cfg.get("relax_steps", 10))
            else:
                X, info = c.solve(full, latent, tol=1e-6, max_iter=cfg.get("max_iter", 200))
                if cfg.get("relax_steps", 10) > 0:
                    X, energies = c.relax_latents(X, latent, steps=cfg.get("relax_steps", 10))
                    info = {**info, "energy_before": energies[0], "energy_after": energies[-1]}
                L, g = c.consistency(X)
            return L, g, info
        raise ValueError(method)

    def apply(self, grads: Dict, clip: float = 5.0) -> float:
        c = self.cosmos
        for (u, v), p in c.W.items():
            p.grad = np.asarray(grads["W"].get((u, v), np.zeros_like(p.data)), dtype=p.data.dtype)
        for v, p in c.b.items():
            p.grad = np.asarray(grads["b"].get(v, np.zeros_like(p.data)), dtype=p.data.dtype)
        norm = clip_grad_norm(self.params, clip)
        self.opt.step()
        if self.kappa is not None:
            c.enforce_contraction(self.kappa)
        return norm

    # --------------------------------------------------------- evaluate
    def infer(self, obs, U, method: str = "jacobi", tol: float = 1e-6, max_iter: int = 400):
        X, info = self.cosmos.solve(obs, U, tol=tol, max_iter=max_iter, method=method)
        if not info["converged"]:
            X2, info2 = worm_solve(self.cosmos, obs, U, np.random.default_rng(0), max_sweeps=max_iter, tol=tol,
                                   damping=0.5)
            if info2["residual"] < info["residual"]:
                X, info = X2, {**info2, "fallback": True}
        return X, info

    def evaluate(self, split: str = "val", observed_sets: Optional[List[Sequence[str]]] = None,
                 max_samples: int = 2000) -> Dict[str, object]:
        """NMSE of every unobserved data node for each observed set (default: leave-one-out)."""
        n = len(self.data[self.data_nodes[0]][split])
        idx = np.arange(min(n, max_samples))
        if observed_sets is None:
            observed_sets = [[d for d in self.data_nodes if d != t] for t in self.data_nodes]
        out, iters, conv = {}, [], []
        for obs_set in observed_sets:
            obs, U, targets = self.make_task(idx, obs_set, split)
            X, info = self.infer(obs, U)
            iters.append(info.get("iterations", info.get("sweeps", 0)))
            conv.append(bool(info.get("converged", False)))
            key = "+".join(obs_set)
            out[key] = {t: float(np.sum((X[t] - Y) ** 2) / np.sum(Y ** 2)) for t, Y in targets.items()}
        loo = [list(v.values())[0] for v in out.values()] if all(len(v) >= 1 for v in out.values()) else []
        return {"per_set": out, "mean_nmse": float(np.mean([e for v in out.values() for e in v.values()])),
                "loo_first": loo, "solver_iterations": float(np.mean(iters)), "converged_fraction": float(np.mean(conv))}

    # ------------------------------------------------------------ train
    def train(self, method: str, steps: int, batch: int = 256, eval_every: int = 100, cfg: Optional[Dict] = None,
              clip: float = 5.0, verbose: bool = False, lr_decay: bool = True,
              eval_sets: Optional[List[Sequence[str]]] = None) -> Dict[str, list]:
        cfg = cfg or {}
        hist = {"step": [], "train_loss": [], "val_nmse": [], "spectral_radius": [], "time": [], "fallbacks": [],
                "grad_norm": []}
        base_lr = self.opt.lr
        t0, ema, gnorms = time.time(), None, []
        best = (np.inf, None)
        for step in range(1, steps + 1):
            if lr_decay:
                self.opt.lr = base_lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * step / steps)))
            obs, U, targets = self.sample_task(batch, "train",
                                               n_observed=len(self.data_nodes) if method in ("starprop", "consistency") else None)
            if method in ("starprop", "consistency"):
                obs = {**obs, **targets}
                U = [v for v in self.cosmos.nodes if v not in obs]
                targets = {}
            L, g, _info = self.gradient(method, obs, U, targets, cfg)
            gnorms.append(self.apply(g, clip))
            ema = L if ema is None else 0.95 * ema + 0.05 * L
            if step % eval_every == 0 or step == steps:
                ev = self.evaluate("val", eval_sets, max_samples=1000)
                obs_e, U_e, _t = self.make_task(np.arange(64), self.data_nodes[:1], "val")
                X_e, _ = self.infer(obs_e, U_e)
                rho = self.cosmos.spectral_radius(X_e, U_e, n_samples=4)
                hist["step"].append(step)
                hist["train_loss"].append(float(ema))
                hist["val_nmse"].append(ev["mean_nmse"])
                hist["spectral_radius"].append(rho["max"])
                hist["time"].append(time.time() - t0)
                hist["fallbacks"].append(self.fallbacks)
                hist["grad_norm"].append(float(np.mean(gnorms[-eval_every:])))
                if ev["mean_nmse"] < best[0]:
                    best = (ev["mean_nmse"], self.cosmos.get_vector().copy())
                if verbose:
                    print(f"[cosmos-{method}] step {step} loss {ema:.5f} val {ev['mean_nmse']:.4f} ρ {rho['max']:.3f}",
                          flush=True)
        if best[1] is not None:
            self.cosmos.set_vector(best[1])
        self.opt.lr = base_lr
        hist["best_val"] = best[0]
        return hist
