"""DLFunctionalRegressionLoopBootstrapStarSystem.

WORMPROPAGATION_PRIME, eq. (0.11)–(0.16):

    X1 = f1(X5, X4, ε1),  X2 = f2(X1, X5, ε2),  X3 = f3(X1, X2, X3, ε3),
    X4 = f4(X2, X3, ε4),  X5 = f5(X4, ε5),      X6 = f6(X4, X5, ε6)

"Loop until convergence in the graph … Estimate f1 … f6 … One could regard
this as learning adjacency matrix A by estimation Â … We loop 1 → 2 → … → 6 →
1 → … to bootstrap data … (***) One restriction is to let X_j depend on
X_i1, X_i2, X_i3 with j > i1, i2, i3. Then, OLS, e.g. brings no problem."

Implemented here:
* :class:`CyclicSEM` – the cyclic nonlinear system, sampled at its equilibrium
* :class:`GatedRegressor` – f̂_j with learnable input gates (group-lasso) → Â
* loop-bootstrap generation of artificial data and loop imputation
* linear analysis: OLS simultaneity bias in the cyclic system vs. the DAG
  restriction, and full-information maximum likelihood with log|det(I − A)|
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..autodiff import Tensor, no_grad
from ..autodiff import functional as F
from ..nn import MLP, Module, Parameter
from ..optim import TrainConfig, make_optimizer, train_loop

DOC_PARENTS = {1: (5, 4), 2: (1, 5), 3: (1, 2, 3), 4: (2, 3), 5: (4,), 6: (4, 5)}


class CyclicSEM:
    def __init__(self, parents: Dict[int, Sequence[int]] = None, dim: int = 6, gain: float = 0.9,
                 noise: float = 0.4, seed: int = 0, nonlinear: bool = True):
        self.parents = {int(k): tuple(v) for k, v in (parents or DOC_PARENTS).items()}
        self.vars = sorted(self.parents)
        self.dim, self.noise, self.nonlinear = dim, noise, nonlinear
        rng = np.random.default_rng(seed)
        self.W = {}
        for j in self.vars:
            pa = self.parents[j]
            for i in pa:
                M = rng.normal(size=(dim, dim))
                M = M / np.linalg.norm(M, 2) * gain / len(pa)
                self.W[(i, j)] = M
        self.b = {j: rng.normal(size=dim) * 0.3 for j in self.vars}

    def f(self, X: Dict[int, np.ndarray], j: int) -> np.ndarray:
        pre = self.b[j] + sum(X[i] @ self.W[(i, j)] for i in self.parents[j])
        return 1.5 * np.tanh(pre) if self.nonlinear else pre

    def sample(self, n: int, rng: np.random.Generator, sweeps: int = 300, tol: float = 1e-10):
        eps = {j: rng.normal(size=(n, self.dim)) * self.noise for j in self.vars}
        X = {j: np.zeros((n, self.dim)) for j in self.vars}
        for sweep in range(sweeps):
            delta = 0.0
            for j in self.vars:
                new = self.f(X, j) + eps[j]
                delta = max(delta, float(np.max(np.abs(new - X[j]))))
                X[j] = new
            if delta < tol:
                break
        return X, eps, sweep + 1

    def adjacency(self) -> np.ndarray:
        J = len(self.vars)
        A = np.zeros((J, J), dtype=int)
        for j in self.vars:
            for i in self.parents[j]:
                A[self.vars.index(i), self.vars.index(j)] = 1
        return A


class GatedRegressor(Module):
    """f̂_j(x) = MLP( ⊕_i g_i x_i ): one learnable gate per candidate input group."""

    def __init__(self, n_inputs: int, dim: int, hidden: int = 64, rng=None):
        super().__init__()
        self.n_inputs, self.dim = n_inputs, dim
        self.gates = Parameter(np.ones(n_inputs) * 0.5)
        self.net = MLP([n_inputs * dim, hidden, hidden, dim], rng=rng)

    def forward(self, x):
        n = x.shape[0]
        g = F.reshape(F.broadcast_to(F.reshape(self.gates, (1, self.n_inputs, 1)), (1, self.n_inputs, self.dim)),
                      (1, self.n_inputs * self.dim))
        return self.net(F.mul(x, g))


def learn_structure(X_train: Dict[int, np.ndarray], X_val: Dict[int, np.ndarray], vars_: Sequence[int],
                    lam: float = 3e-3, steps: int = 2500, hidden: int = 64, seed: int = 0):
    """Fit f̂_j on all other variables with a group-lasso penalty on the gates.

    Returns the gate magnitude matrix G[i, j] (input i → output j), the
    regressors and their validation NMSE."""
    J = len(vars_)
    G = np.zeros((J, J))
    regs, val_nmse = {}, {}
    rng = np.random.default_rng(seed)
    for jj, j in enumerate(vars_):
        inputs = [i for i in vars_ if i != j]
        Xtr = np.concatenate([X_train[i] for i in inputs], axis=1).astype(np.float32)
        Xva = np.concatenate([X_val[i] for i in inputs], axis=1).astype(np.float32)
        ytr, yva = X_train[j].astype(np.float32), X_val[j].astype(np.float32)
        reg = GatedRegressor(len(inputs), X_train[j].shape[1], hidden, rng=rng)

        def loss_fn(idx, reg=reg, Xtr=Xtr, ytr=ytr):
            fit = F.mse_loss(reg(Tensor(Xtr[idx])), Tensor(ytr[idx]))
            return F.add(fit, F.mul(lam, F.sum(F.abs(reg.gates))))

        def eval_fn(reg=reg, Xva=Xva, yva=yva):
            with no_grad():
                pred = reg(Tensor(Xva)).data
            return float(np.sum((pred - yva) ** 2) / np.sum((yva - yva.mean(0)) ** 2))

        hist = train_loop(reg.parameters(), loss_fn, len(Xtr), TrainConfig(steps=steps, lr=3e-3, batch_size=256,
                                                                           eval_every=500, seed=seed), eval_fn,
                          restore_best=False)
        regs[j] = (reg, inputs)
        val_nmse[j] = hist["val_loss"][-1]
        for k, i in enumerate(inputs):
            G[vars_.index(i), jj] = abs(float(reg.gates.data[k]))
    return G, regs, val_nmse


def structure_metrics(G: np.ndarray, A_true: np.ndarray, threshold: Optional[float] = None) -> Dict[str, float]:
    """Precision/recall/F1/SHD at a threshold (default: largest gap) and AUROC."""
    mask = ~np.eye(len(A_true), dtype=bool)
    scores, truth = G[mask], A_true[mask].astype(bool)
    if threshold is None:
        s = np.sort(scores)
        gaps = np.diff(s)
        threshold = float(0.5 * (s[np.argmax(gaps)] + s[np.argmax(gaps) + 1]))
    pred = scores > threshold
    tp, fp, fn = int(np.sum(pred & truth)), int(np.sum(pred & ~truth)), int(np.sum(~pred & truth))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n_pos, n_neg = truth.sum(), (~truth).sum()
    auroc = (ranks[truth].sum() - n_pos * (n_pos + 1) / 2) / max(n_pos * n_neg, 1)
    return {"threshold": threshold, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12), "shd": fp + fn, "auroc": float(auroc)}


def predict_reg(reg_inputs, X: Dict[int, np.ndarray]) -> np.ndarray:
    reg, inputs = reg_inputs
    n = len(next(iter(X.values())))
    x = (np.concatenate([X[i] for i in inputs], axis=1) if inputs
         else np.zeros((n, reg.net.sizes[0] if hasattr(reg, "net") and hasattr(reg.net, "sizes") else 1)))
    reg.eval()
    with no_grad():
        out = reg(Tensor(x.astype(np.float32))).data
    reg.train()
    return out


def loop_gain(maps, X: Dict[int, np.ndarray], vars_: Sequence[int], n_points: int = 16, eps: float = 1e-3) -> Dict[str, float]:
    """Spectral radius of the Jacobian of the loop map x ↦ (f_j(x))_j at data points.

    ``maps(X)`` returns {j: f_j(X)}.  A radius > 1 means the loop iteration
    x ← f(x) + ε is locally expansive (the bootstrap loop diverges)."""
    pts = {j: X[j][:n_points].astype(np.float64) for j in vars_}
    dims = [pts[j].shape[1] for j in vars_]
    total = int(sum(dims))
    base = maps(pts)
    J = np.zeros((n_points, total, total))
    col = 0
    for jj, j in enumerate(vars_):
        for c in range(dims[jj]):
            pert = {k: v.copy() for k, v in pts.items()}
            pert[j][:, c] += eps
            out = maps(pert)
            row = 0
            for kk, k in enumerate(vars_):
                J[:, row:row + dims[kk], col] = (out[k] - base[k]) / eps
                row += dims[kk]
            col += 1
    radii = [float(np.max(np.abs(np.linalg.eigvals(J[i])))) for i in range(n_points)]
    return {"mean": float(np.mean(radii)), "max": float(np.max(radii))}


def loop_bootstrap(regs, residuals: Dict[int, np.ndarray], vars_: Sequence[int], n: int, rng: np.random.Generator,
                   sweeps: int = 100, tol: float = 1e-6, init: Optional[Dict[int, np.ndarray]] = None,
                   clamp: Optional[Dict[int, np.ndarray]] = None):
    """Generate artificial data by looping the estimated system 1 → 2 → … → J → 1 …

    ε̂_j are resampled from the training residuals; ``clamp`` fixes observed
    variables (loop imputation)."""
    dim = residuals[vars_[0]].shape[1]
    eps = {j: residuals[j][rng.integers(len(residuals[j]), size=n)] for j in vars_}
    X = {j: (init[j].copy() if init is not None else rng.normal(size=(n, dim)).astype(np.float32)) for j in vars_}
    if clamp:
        X.update({j: v.copy() for j, v in clamp.items()})
    delta = np.inf
    for sweep in range(sweeps):
        delta = 0.0
        for j in vars_:
            if clamp and j in clamp:
                continue
            new = predict_reg(regs[j], X) + (eps[j] if not clamp else 0.0)
            delta = max(delta, float(np.max(np.abs(new - X[j]))))
            X[j] = new
        if delta < tol:
            break
    return X, {"sweeps": sweep + 1, "delta": delta}


def rbf_mmd(X: np.ndarray, Y: np.ndarray, gamma: Optional[float] = None, max_n: int = 1500) -> float:
    X, Y = X[:max_n].astype(np.float64), Y[:max_n].astype(np.float64)
    Z = np.concatenate([X, Y])
    d2 = np.sum(Z ** 2, 1)[:, None] + np.sum(Z ** 2, 1)[None, :] - 2 * Z @ Z.T
    if gamma is None:
        gamma = 1.0 / np.median(d2[d2 > 0])
    K = np.exp(-gamma * d2)
    n = len(X)
    kxx, kyy, kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    return float(kxx.mean() + kyy.mean() - 2 * kxy.mean())


# --------------------------------------------------------------------------
# linear analysis: simultaneity bias and full-information maximum likelihood
# --------------------------------------------------------------------------
def linear_system(parents: Dict[int, Sequence[int]], scale: float = 0.45, seed: int = 0, dag: bool = False):
    """Scalar linear SEM x = A^T x + e on the document graph (optionally DAG-restricted)."""
    rng = np.random.default_rng(seed)
    vars_ = sorted(parents)
    J = len(vars_)
    A = np.zeros((J, J))
    for j in vars_:
        for i in parents[j]:
            if i == j or (dag and not i < j):
                continue
            A[vars_.index(i), vars_.index(j)] = rng.uniform(0.5, 1.0) * scale * rng.choice([-1, 1])
    return A


def sample_linear(A: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    J = len(A)
    E = rng.normal(size=(n, J))
    return E @ np.linalg.inv(np.eye(J) - A)  # rows x = A^T x + e  ⇔  x (I − A) = e


def ols_estimate(X: np.ndarray, A_support: np.ndarray) -> np.ndarray:
    J = X.shape[1]
    est = np.zeros((J, J))
    for j in range(J):
        pa = np.where(A_support[:, j])[0]
        if len(pa) == 0:
            continue
        coef, *_ = np.linalg.lstsq(X[:, pa], X[:, j], rcond=None)
        est[pa, j] = coef
    return est


def fiml_estimate(X: np.ndarray, A_support: np.ndarray, steps: int = 1500, lr: float = 0.02,
                  noise_var: bool = True) -> Tuple[np.ndarray, List[float]]:
    """Maximise the Gaussian likelihood of x (I − A) = e with free A on the support:
    ℓ(A) = n log|det(I − A)| − ½ Σ_i ||(x_i (I − A)) / σ||² − n Σ log σ (autodiff with logdet)."""
    from ..autodiff import default_dtype
    J = X.shape[1]
    with default_dtype(np.float64):
        free = Parameter(np.zeros((J, J)), dtype=np.float64)
        log_s = Parameter(np.zeros(J), dtype=np.float64)
        mask = Tensor(A_support.astype(np.float64), dtype=np.float64)
        Xt = Tensor(X, dtype=np.float64)
        eye = Tensor(np.eye(J), dtype=np.float64)
        params = [free, log_s] if noise_var else [free]
        opt = make_optimizer("adam", params, lr)
        n = len(X)
        history = []
        for _ in range(steps):
            A = F.mul(free, mask)
            IA = F.sub(eye, A)
            resid = F.div(F.matmul(Xt, IA), F.exp(log_s))
            nll = F.sub(F.add(F.mul(0.5 / n, F.sum(F.square(resid))), F.sum(log_s)), F.logdet(IA))
            opt.zero_grad()
            nll.backward()
            opt.step()
            history.append(float(nll.data))
    return (free.data * A_support), history


# --------------------------------------------------------------------------
# structural refits and samplers
# --------------------------------------------------------------------------
class SetRegressor(Module):
    """f̂_j(x_{inputs}) — a plain MLP on a given set of input variables."""

    def __init__(self, n_inputs: int, dim: int, hidden: int = 64, rng=None):
        super().__init__()
        self.net = MLP([max(n_inputs, 1) * dim, hidden, hidden, dim], rng=rng)

    def forward(self, x):
        return self.net(x)


def fit_regressors(X_train: Dict[int, np.ndarray], X_val: Dict[int, np.ndarray], inputs: Dict[int, Sequence[int]],
                   steps: int = 2500, hidden: int = 64, seed: int = 0):
    """Fit f̂_j on the given input sets (e.g. the learned or true parents)."""
    regs, val = {}, {}
    rng = np.random.default_rng(seed)
    for j, ins in inputs.items():
        ins = list(ins)
        if ins:
            Xtr = np.concatenate([X_train[i] for i in ins], axis=1).astype(np.float32)
            Xva = np.concatenate([X_val[i] for i in ins], axis=1).astype(np.float32)
        else:  # parentless variable: the regressor reduces to a learned constant
            Xtr = np.zeros((len(X_train[j]), X_train[j].shape[1]), dtype=np.float32)
            Xva = np.zeros((len(X_val[j]), X_val[j].shape[1]), dtype=np.float32)
        ytr, yva = X_train[j].astype(np.float32), X_val[j].astype(np.float32)
        reg = SetRegressor(len(ins), X_train[j].shape[1], hidden, rng=rng)

        def loss_fn(idx, reg=reg, Xtr=Xtr, ytr=ytr):
            return F.mse_loss(reg(Tensor(Xtr[idx])), Tensor(ytr[idx]))

        def eval_fn(reg=reg, Xva=Xva, yva=yva):
            with no_grad():
                pred = reg(Tensor(Xva)).data
            return float(np.sum((pred - yva) ** 2) / np.sum((yva - yva.mean(0)) ** 2))

        hist = train_loop(reg.parameters(), loss_fn, len(Xtr), TrainConfig(steps=steps, lr=3e-3, batch_size=256,
                                                                           eval_every=500, seed=seed), eval_fn)
        regs[j] = (reg, ins)
        val[j] = hist["best_val"]
    return regs, val


def gibbs_dependency_network(regs, residuals: Dict[int, np.ndarray], vars_: Sequence[int], n: int,
                             rng: np.random.Generator, init: Dict[int, np.ndarray], sweeps: int = 30):
    """Ordered pseudo-Gibbs sampling with full conditionals: every sweep draws
    fresh residuals x_j ← f̂_j(x_{−j}) + ε̂_j (Heckerman et al., dependency networks)."""
    X = {j: init[j][rng.integers(len(init[j]), size=n)].astype(np.float32) for j in vars_}
    for _ in range(sweeps):
        for j in vars_:
            eps = residuals[j][rng.integers(len(residuals[j]), size=n)]
            X[j] = predict_reg(regs[j], X) + eps
    return X
