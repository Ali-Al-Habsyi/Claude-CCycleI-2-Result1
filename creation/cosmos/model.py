"""DLCosmos: an equilibrium network on a complete bidirectional graph.

WORMPROPAGATION_PRIME, eq. (0.1)–(0.6) and (0.9):

    x_v = σ_v( ⊕_{u ∈ in(v)} M_{uv} x_u  + b_v )

``⊕`` is concatenation: the state of node v is partitioned into blocks, block
u being written by neighbour u ("delegation-split" of x_v over its
in-neighbours).  With ``aggregator='sum'`` the messages are added instead.

Given observed (clamped) nodes O, the unobserved nodes U are the fixed point
x_U = F_U(x_U, x_O) (*OuterConvergence*).  This module implements, with
explicit matrix algebra (row-vector convention X_v ∈ R^{B×d_v}):

* fixed-point solvers (Jacobi, Gauss–Seidel, damped)
* the Jacobian ∂F_U/∂x_U and its spectral radius (convergence certificate)
* forward-mode sensitivities dx/dθ iterated to convergence (*InnerConvergence*)
* the adjoint (reverse-mode) implicit gradient  λ = J^T λ + ∂L/∂x,  dL/dθ = (∂F/∂θ)^T λ
* the consistency ("all-towards-one") loss Σ_v ||F_v(x) − x_v||² and its gradient
* the linear closed form  x_U = (I − H)^{-1} G  (the document's x_F = (I − H)^{-1} G)
* Gauss–Newton / Newton–Raphson solves for an isolated parameter matrix
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..graph.cbg import Graph
from ..nn.module import Parameter

ACT = {
    "tanh": (np.tanh, lambda pre, val: 1.0 - val * val),
    "identity": (lambda p: p, lambda pre, val: np.ones_like(pre)),
    "sigmoid": (lambda p: 0.5 * (1.0 + np.tanh(0.5 * p)), lambda pre, val: val * (1.0 - val)),
    "softsign": (lambda p: p / (1.0 + np.abs(p)), lambda pre, val: 1.0 / (1.0 + np.abs(pre)) ** 2),
}


def _split_sizes(total: int, parts: int) -> List[int]:
    if parts == 0:
        return []
    if total < parts:
        raise ValueError(f"cannot delegate a {total}-dimensional state over {parts} in-neighbours")
    base, extra = divmod(total, parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


class DLCosmos:
    def __init__(self, graph: Graph, dims: Dict[str, int], activations: Optional[Dict[str, str]] = None,
                 aggregator: str = "concat", init_scale: float = 0.6, seed: int = 0, dtype=np.float64):
        self.graph = graph
        self.nodes = list(graph.nodes)
        self.in_nb = {v: graph.in_neighbors(v) for v in self.nodes}
        self.out_nb = {v: graph.out_neighbors(v) for v in self.nodes}
        self.dims = {v: int(dims[v]) for v in self.nodes}
        activations = activations or {}
        self.act = {v: activations.get(v, "tanh") for v in self.nodes}
        self.aggregator = aggregator
        self.dtype = dtype
        rng = np.random.default_rng(seed)
        self.W: Dict[Tuple[str, str], Parameter] = {}
        self.b: Dict[str, Parameter] = {}
        self.cols: Dict[Tuple[str, str], slice] = {}
        for v in self.nodes:
            ins = self.in_nb[v]
            dv = self.dims[v]
            if aggregator == "concat":
                sizes = _split_sizes(dv, len(ins))
            else:
                sizes = [dv] * len(ins)
            offset = 0
            for u, m in zip(ins, sizes):
                du = self.dims[u]
                fan = du if aggregator == "concat" else du * max(len(ins), 1)
                w = rng.normal(size=(du, m)) * init_scale / math.sqrt(fan)
                self.W[(u, v)] = Parameter(w.astype(dtype), dtype=dtype)
                self.cols[(u, v)] = slice(offset, offset + m) if aggregator == "concat" else slice(0, dv)
                if aggregator == "concat":
                    offset += m
            self.b[v] = Parameter(np.zeros(dv, dtype=dtype), dtype=dtype)

    # ------------------------------------------------------------- params
    def parameters(self) -> List[Parameter]:
        return [self.W[k] for k in sorted(self.W)] + [self.b[v] for v in self.nodes]

    def named_parameters(self) -> List[Tuple[str, Parameter]]:
        return ([(f"M_{u}->{v}", self.W[(u, v)]) for (u, v) in sorted(self.W)]
                + [(f"b_{v}", self.b[v]) for v in self.nodes])

    def num_parameters(self) -> int:
        return int(sum(p.data.size for p in self.parameters()))

    def get_vector(self) -> np.ndarray:
        return np.concatenate([p.data.reshape(-1) for p in self.parameters()])

    def set_vector(self, vec: np.ndarray) -> None:
        o = 0
        for p in self.parameters():
            n = p.data.size
            p.data = vec[o:o + n].reshape(p.data.shape).astype(self.dtype)
            o += n

    def grads_to_vector(self, grads: Dict) -> np.ndarray:
        out = []
        for (u, v) in sorted(self.W):
            out.append(grads["W"].get((u, v), np.zeros_like(self.W[(u, v)].data)).reshape(-1))
        for v in self.nodes:
            out.append(grads["b"].get(v, np.zeros_like(self.b[v].data)).reshape(-1))
        return np.concatenate(out)

    def zero_grads(self) -> Dict:
        return {"W": {}, "b": {}}

    # ------------------------------------------------------------ forward
    def preact(self, X: Dict[str, np.ndarray], v: str) -> np.ndarray:
        B = len(next(iter(X.values())))
        pre = np.empty((B, self.dims[v]), dtype=self.dtype)
        pre[:] = self.b[v].data
        for u in self.in_nb[v]:
            pre[:, self.cols[(u, v)]] += X[u] @ self.W[(u, v)].data
        return pre

    def F(self, X: Dict[str, np.ndarray], v: str) -> np.ndarray:
        return ACT[self.act[v]][0](self.preact(X, v))

    def _dact(self, v: str, pre: np.ndarray, val: np.ndarray) -> np.ndarray:
        return ACT[self.act[v]][1](pre, val)

    def init_state(self, obs: Dict[str, np.ndarray], U: Sequence[str], X0: Optional[Dict[str, np.ndarray]] = None):
        B = len(next(iter(obs.values())))
        X = {v: np.asarray(obs[v], dtype=self.dtype) for v in obs}
        for v in U:
            X[v] = np.array(X0[v], dtype=self.dtype) if X0 is not None and v in X0 else np.zeros((B, self.dims[v]), self.dtype)
        return X

    def solve(self, obs: Dict[str, np.ndarray], U: Sequence[str], X0=None, method: str = "jacobi",
              damping: float = 1.0, tol: float = 1e-6, max_iter: int = 300, order: Optional[Sequence[str]] = None):
        """OuterConvergence: iterate the node equations of U until the RMS update < tol."""
        X = self.init_state(obs, U, X0)
        hist = []
        res = np.inf
        it = 0
        for it in range(1, max_iter + 1):
            if method == "jacobi":
                new = {v: self.F(X, v) for v in U}
                res = max(float(np.sqrt(np.mean((new[v] - X[v]) ** 2))) for v in U) if U else 0.0
                for v in U:
                    X[v] = (1.0 - damping) * X[v] + damping * new[v]
            elif method == "gauss_seidel":
                res = 0.0
                for v in (order or U):
                    new_v = self.F(X, v)
                    res = max(res, float(np.sqrt(np.mean((new_v - X[v]) ** 2))))
                    X[v] = (1.0 - damping) * X[v] + damping * new_v
            else:
                raise ValueError(method)
            hist.append(res)
            if not np.isfinite(res) or res > 1e6:
                break
            if res < tol:
                break
        return X, {"iterations": it, "residual": res, "converged": bool(res < tol), "history": hist}

    # ----------------------------------------------------------- jacobian
    def jacobian(self, X: Dict[str, np.ndarray], U: Sequence[str], sample: int = 0) -> np.ndarray:
        """Dense ∂F_U/∂x_U for one sample (column-vector convention)."""
        offs, o = {}, 0
        for v in U:
            offs[v] = o
            o += self.dims[v]
        J = np.zeros((o, o))
        Xs = {k: val[sample:sample + 1] for k, val in X.items()}
        for v in U:
            pre = self.preact(Xs, v)
            d = self._dact(v, pre, ACT[self.act[v]][0](pre))[0]
            for u in self.in_nb[v]:
                if u not in offs:
                    continue
                cols = self.cols[(u, v)]
                block = np.zeros((self.dims[v], self.dims[u]))
                block[cols, :] = self.W[(u, v)].data.T
                J[offs[v]:offs[v] + self.dims[v], offs[u]:offs[u] + self.dims[u]] = d[:, None] * block
        return J

    def spectral_radius(self, X: Dict[str, np.ndarray], U: Sequence[str], n_samples: int = 8) -> Dict[str, float]:
        B = len(next(iter(X.values())))
        radii = []
        for s in range(min(n_samples, B)):
            eig = np.linalg.eigvals(self.jacobian(X, U, s))
            radii.append(float(np.max(np.abs(eig))) if len(eig) else 0.0)
        return {"mean": float(np.mean(radii)), "max": float(np.max(radii))}

    # --------------------------------------------------------------- loss
    @staticmethod
    def loss(X: Dict[str, np.ndarray], targets: Dict[str, np.ndarray]) -> Tuple[float, Dict[str, np.ndarray]]:
        """L = Σ_t mean((X_t − Y_t)²) and dL/dX_t."""
        total, grads = 0.0, {}
        for t, Y in targets.items():
            diff = X[t] - Y
            total += float(np.mean(diff * diff))
            grads[t] = 2.0 * diff / diff.size
        return total, grads

    # ------------------------------------------------- adjoint / reverse
    def vjp(self, X: Dict[str, np.ndarray], U: Sequence[str], lam: Dict[str, np.ndarray],
            param_grads: bool = False, cache: Optional[Dict] = None):
        """Vector–Jacobian products of F_U at X:  (J^T λ)_u for u ∈ U and, optionally,
        (∂F_U/∂θ)^T λ."""
        cache = cache if cache is not None else {}
        out = {u: np.zeros_like(X[u]) for u in U}
        grads = self.zero_grads() if param_grads else None
        Uset = set(U)
        for v in U:
            if v not in cache:
                pre = self.preact(X, v)
                val = ACT[self.act[v]][0](pre)
                cache[v] = self._dact(v, pre, val)
            delta = lam[v] * cache[v]
            for u in self.in_nb[v]:
                cols = self.cols[(u, v)]
                dcols = delta[:, cols]
                if u in Uset:
                    out[u] += dcols @ self.W[(u, v)].data.T
                if param_grads:
                    grads["W"][(u, v)] = grads["W"].get((u, v), 0.0) + X[u].T @ dcols
            if param_grads:
                grads["b"][v] = grads["b"].get(v, 0.0) + delta.sum(axis=0)
        return out, grads

    def implicit_gradient(self, obs, U, targets, X0=None, tol: float = 1e-7, max_iter: int = 500,
                          adjoint_tol: float = 1e-9, damping: float = 1.0):
        """Exact gradient of L(x*_U) through the fixed point (implicit function theorem)."""
        X, info = self.solve(obs, U, X0=X0, tol=tol, max_iter=max_iter, damping=damping)
        L, gL = self.loss(X, targets)
        g = {u: gL.get(u, np.zeros_like(X[u])) for u in U}
        lam = {u: g[u].copy() for u in U}
        cache = {}
        adj_hist, it = [], 0
        for it in range(1, max_iter + 1):
            jt, _ = self.vjp(X, U, lam, cache=cache)
            new = {u: jt[u] + g[u] for u in U}
            res = max(float(np.max(np.abs(new[u] - lam[u]))) for u in U)
            lam = new
            adj_hist.append(res)
            if res < adjoint_tol or not np.isfinite(res):
                break
        _, grads = self.vjp(X, U, lam, param_grads=True, cache=cache)
        info.update(adjoint_iterations=it, adjoint_residual=adj_hist[-1] if adj_hist else 0.0,
                    adjoint_history=adj_hist)
        return L, grads, X, info

    # ----------------------------------------------- forward / InnerConvergence
    def jvp_fixed_point(self, X: Dict[str, np.ndarray], U: Sequence[str], dW: Dict, db: Dict,
                        tol: float = 1e-10, max_iter: int = 1000):
        """Iterate the sensitivity equations dx_v = σ'_v ⊙ (Σ_u dx_u M_uv + x_u dM_uv + db_v)
        until convergence (InnerConvergence)."""
        Uset = set(U)
        dX = {u: np.zeros_like(X[u]) for u in U}
        dsig, const = {}, {}
        for v in U:
            pre = self.preact(X, v)
            dsig[v] = self._dact(v, pre, ACT[self.act[v]][0](pre))
            c = np.zeros_like(pre)
            c[:] = db.get(v, 0.0)
            for u in self.in_nb[v]:
                if (u, v) in dW:
                    c[:, self.cols[(u, v)]] += X[u] @ dW[(u, v)]
            const[v] = c
        hist, it = [], 0
        for it in range(1, max_iter + 1):
            new = {}
            for v in U:
                acc = const[v].copy()
                for u in self.in_nb[v]:
                    if u in Uset:
                        acc[:, self.cols[(u, v)]] += dX[u] @ self.W[(u, v)].data
                new[v] = dsig[v] * acc
            res = max(float(np.max(np.abs(new[v] - dX[v]))) for v in U)
            dX = new
            hist.append(res)
            if res < tol or not np.isfinite(res):
                break
        return dX, {"iterations": it, "residual": hist[-1] if hist else 0.0, "history": hist}

    def directional_derivative(self, obs, U, targets, dW, db, X0=None, tol=1e-10):
        X, _ = self.solve(obs, U, X0=X0, tol=tol, max_iter=2000)
        _, gL = self.loss(X, targets)
        dX, info = self.jvp_fixed_point(X, U, dW, db)
        return float(sum(np.sum(gL[t] * dX[t]) for t in targets)), info

    # ------------------------------------------------- consistency objective
    def consistency(self, X: Dict[str, np.ndarray], nodes: Optional[Iterable[str]] = None, grads: bool = True,
                    weights: Optional[Dict[str, float]] = None):
        """Σ_v w_v mean((F_v(x) − x_v)²) with all states given (pseudo-likelihood)."""
        nodes = list(nodes) if nodes is not None else self.nodes
        total = 0.0
        g = self.zero_grads() if grads else None
        for v in nodes:
            w = 1.0 if weights is None else weights.get(v, 1.0)
            pre = self.preact(X, v)
            val = ACT[self.act[v]][0](pre)
            diff = val - X[v]
            total += w * float(np.mean(diff * diff))
            if grads:
                delta = w * 2.0 * diff / diff.size * self._dact(v, pre, val)
                for u in self.in_nb[v]:
                    cols = self.cols[(u, v)]
                    g["W"][(u, v)] = X[u].T @ delta[:, cols]
                g["b"][v] = delta.sum(axis=0)
        return total, g

    def energy_terms(self, X: Dict[str, np.ndarray]):
        """Per-node residuals r_v = F_v(x) − x_v and back-signals r_v ⊙ σ'_v / d_v; energy E = Σ_v mean_b ||r_v||²/d_v."""
        diff, delta, E = {}, {}, 0.0
        for v in self.nodes:
            pre = self.preact(X, v)
            val = ACT[self.act[v]][0](pre)
            diff[v] = val - X[v]
            E += float(np.mean(np.sum(diff[v] ** 2, axis=1))) / self.dims[v]
            delta[v] = diff[v] * self._dact(v, pre, val) / self.dims[v]
        return E, diff, delta

    def relax_latents(self, X: Dict[str, np.ndarray], latent: Sequence[str], steps: int = 10, eta: float = 0.25):
        """Energy relaxation of the latent (interlink) states with every data node clamped.

        Minimises E(x_L) = Σ_v ||F_v(x) − x_v||² / d_v over the latent states by
        preconditioned gradient steps (step η·d_u for node u), starting from the
        fixed-point / worm imputation, with step halving when E would increase.
        At the fixed point of the latent nodes their residual is exactly zero, so
        consistency training alone gives the links *into* latent nodes no
        gradient; after relaxation the latent states also explain their
        out-neighbours ("both directions of the star") and those links learn.
        """
        X = {k: v.copy() for k, v in X.items()}
        latent = list(latent)
        E, diff, delta = self.energy_terms(X)
        energies = [E]
        for _ in range(steps):
            grad = {}
            for u in latent:
                g = -diff[u] / self.dims[u]
                for v in self.out_nb[u]:
                    g = g + delta[v][:, self.cols[(u, v)]] @ self.W[(u, v)].data.T
                grad[u] = g
            step = eta
            for _try in range(6):
                Xn = dict(X)
                for u in latent:
                    Xn[u] = X[u] - step * self.dims[u] * grad[u]
                En, dn, de = self.energy_terms(Xn)
                if En <= E:
                    break
                step *= 0.5
            else:
                break
            X, E, diff, delta = Xn, En, dn, de
            energies.append(E)
        return X, energies

    # ------------------------------------------------------ closed form
    def closed_form_linear(self, obs: Dict[str, np.ndarray], U: Sequence[str]) -> Dict[str, np.ndarray]:
        """x_U = (x_O A_OU + b_U)(I − A_UU)^{-1} for identity activations on U."""
        for v in U:
            if self.act[v] != "identity":
                raise ValueError("closed form requires identity activations on the unobserved nodes")
        offs, o = {}, 0
        for v in U:
            offs[v] = o
            o += self.dims[v]
        A = np.zeros((o, o))
        B = len(next(iter(obs.values())))
        rhs = np.zeros((B, o))
        for v in U:
            sl_v = slice(offs[v], offs[v] + self.dims[v])
            rhs[:, sl_v] += self.b[v].data
            for u in self.in_nb[v]:
                cols = self.cols[(u, v)]
                W = self.W[(u, v)].data
                if u in offs:
                    A[offs[u]:offs[u] + self.dims[u], offs[v] + cols.start:offs[v] + cols.stop] = W
                else:
                    rhs[:, offs[v] + cols.start:offs[v] + cols.stop] += obs[u] @ W
        sol = np.linalg.solve((np.eye(o) - A).T, rhs.T).T
        return {v: sol[:, offs[v]:offs[v] + self.dims[v]] for v in U}

    # ------------------------------------------------ Newton / Gauss–Newton
    def gauss_newton_node(self, X: Dict[str, np.ndarray], v: str, iters: int = 3, damping: float = 1e-3) -> float:
        """Minimise mean((σ(Z W + b) − x_v)²) over the incoming matrices of v.

        Each output column j is an isolated weighted least-squares problem
        (Z̃^T S_j² Z̃ + μ I) Δw_j = −Z̃^T (S_j r_j), the Gauss–Newton (Newton–Raphson
        on the isolated matrix) step of the documents' 5-step recipe.
        """
        ins = self.in_nb[v]
        Y = X[v]
        Bn = len(Y)
        loss = np.nan
        for _ in range(iters):
            pre = self.preact(X, v)
            val = ACT[self.act[v]][0](pre)
            r = val - Y
            s = self._dact(v, pre, val)
            loss = float(np.mean(r * r))
            for j in range(self.dims[v]):
                srcs = [u for u in ins if self.cols[(u, v)].start <= j < self.cols[(u, v)].stop]
                Z = np.concatenate([X[u] for u in srcs] + [np.ones((Bn, 1))], axis=1)
                Zs = Z * s[:, j:j + 1]
                A = Zs.T @ Zs + damping * Bn * np.eye(Z.shape[1])
                step = np.linalg.solve(A, -(Zs.T @ (s[:, j] * r[:, j])))
                o = 0
                for u in srcs:
                    c = j - self.cols[(u, v)].start
                    du = self.dims[u]
                    self.W[(u, v)].data[:, c] += step[o:o + du]
                    o += du
                self.b[v].data[j] += step[-1]
        pre = self.preact(X, v)
        r = ACT[self.act[v]][0](pre) - Y
        return float(np.mean(r * r))

    def isolate_link_least_squares(self, X: Dict[str, np.ndarray], u: str, v: str, ridge: float = 1e-6) -> float:
        """Isolate M_uv: with σ invertible, solve σ^{-1}(x_v) − (other messages) = x_u M_uv + b exactly."""
        cols = self.cols[(u, v)]
        target = X[v][:, cols]
        if self.act[v] == "tanh":
            target = np.arctanh(np.clip(target, -0.999, 0.999))
        elif self.act[v] == "sigmoid":
            t = np.clip(target, 1e-3, 1 - 1e-3)
            target = np.log(t / (1 - t))
        other = np.zeros_like(target)
        other[:] = self.b[v].data[cols]
        for w in self.in_nb[v]:
            if w != u and self.cols[(w, v)] == cols:
                other += X[w] @ self.W[(w, v)].data
        resid = target - other + self.b[v].data[cols]
        Z = np.concatenate([X[u], np.ones((len(resid), 1))], axis=1)
        sol = np.linalg.solve(Z.T @ Z + ridge * len(Z) * np.eye(Z.shape[1]), Z.T @ resid)
        self.W[(u, v)].data = sol[:-1].astype(self.dtype)
        self.b[v].data[cols] = sol[-1]
        pred = ACT[self.act[v]][0](self.preact(X, v))[:, cols]
        return float(np.mean((pred - X[v][:, cols]) ** 2))

    # ------------------------------------------------- contraction control
    def incoming_gain(self, v: str, U: Optional[Iterable[str]] = None) -> float:
        Us = set(U) if U is not None else set(self.nodes)
        return float(sum(np.linalg.norm(self.W[(u, v)].data, 2) for u in self.in_nb[v] if u in Us))

    def enforce_contraction(self, kappa: float = 0.95, nodes: Optional[Iterable[str]] = None) -> int:
        """Rescale incoming matrices so that Σ_u ||M_uv||₂ ≤ κ (a sufficient
        condition for Jacobi convergence when σ' ≤ 1)."""
        changed = 0
        for v in (nodes or self.nodes):
            g = self.incoming_gain(v)
            if g > kappa:
                for u in self.in_nb[v]:
                    self.W[(u, v)].data = self.W[(u, v)].data * (kappa / g)
                changed += 1
        return changed
