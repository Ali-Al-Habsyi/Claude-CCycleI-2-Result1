"""DLStarSystemization: sampling brains and learning to the n-th order.

"Train Intralink D1 → Store parameters → Retrain Intralink D1 on perhaps a
similar dataset but various parameters of training initialization and
propagation → Store parameters Intralink(2) of D1 → …  To vary Intralink is to
'sample brains', therefore vary hyperparameters (ADAM → RMSProp → v = 5 → v =
3 → α = 2 → α = 4 …)."

* order 1 (learning)                  : brains = intralinks trained with varied optimisers
* order 2 (learning learning)         : interlinks between brains (latent alignment maps)
* order 3 (learning learning learning): links between interlinks — the composition
  law of the alignment maps, measured as the holonomy of map cycles
"""
from __future__ import annotations

from itertools import permutations
from typing import Callable, Dict, List, Sequence

import numpy as np

DEFAULT_VARIATIONS = [
    {"optimizer": "adam", "lr": 1.5e-3, "seed": 0},
    {"optimizer": "adam", "lr": 4e-3, "seed": 1},
    {"optimizer": "adamw", "lr": 1.5e-3, "seed": 2, "weight_decay": 1e-2},
    {"optimizer": "rmsprop", "lr": 5e-4, "seed": 3},
    {"optimizer": "momentum", "lr": 2e-2, "seed": 4, "momentum": 0.9},
    {"optimizer": "nesterov", "lr": 1e-2, "seed": 5, "momentum": 0.95},
    {"optimizer": "adagrad", "lr": 1e-2, "seed": 6},
    {"optimizer": "lion", "lr": 2e-4, "seed": 7},
    {"optimizer": "sgd", "lr": 5e-2, "seed": 8},
    {"optimizer": "adam", "lr": 1.5e-3, "seed": 9},
]


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Centred kernel alignment with linear kernels (Kornblith et al. 2019)."""
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    xty = np.linalg.norm(X.T @ Y, "fro") ** 2
    xtx = np.linalg.norm(X.T @ X, "fro")
    yty = np.linalg.norm(Y.T @ Y, "fro")
    return float(xty / (xtx * yty + 1e-30))


def fit_ridge(X: np.ndarray, Y: np.ndarray, ridge: float = 1e-3):
    """Affine least squares with Tikhonov regularisation: Y ≈ X W + b."""
    Xa = np.concatenate([X, np.ones((len(X), 1))], axis=1).astype(np.float64)
    A = Xa.T @ Xa + ridge * len(X) * np.eye(Xa.shape[1])
    W = np.linalg.solve(A, Xa.T @ Y.astype(np.float64))
    return W[:-1], W[-1]


def apply_affine(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return X @ W + b


def r2(pred: np.ndarray, Y: np.ndarray) -> float:
    return float(1.0 - np.sum((pred - Y) ** 2) / np.sum((Y - Y.mean(0)) ** 2))


def cka_matrix(codes: Sequence[np.ndarray]) -> np.ndarray:
    k = len(codes)
    M = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            M[i, j] = M[j, i] = linear_cka(codes[i], codes[j])
    return M


def interbrain_maps(train: Sequence[np.ndarray], test: Sequence[np.ndarray], ridge: float = 1e-4):
    """Order-2 learning: affine interlinks between every ordered pair of brains."""
    k = len(train)
    R2 = np.eye(k)
    maps = {}
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            W, b = fit_ridge(train[i], train[j], ridge)
            maps[(i, j)] = (W, b)
            R2[i, j] = r2(apply_affine(test[i], W, b), test[j])
    return R2, maps


def holonomy(test: Sequence[np.ndarray], maps: Dict, max_triples: int = 200, seed: int = 0) -> Dict[str, float]:
    """Order-3 learning: do the learned interlinks compose consistently?

    For every triple (a, b, c):  composition error ||T_bc(T_ab(h_a)) − T_ac(h_a)|| and
    loop error ||T_ca(T_bc(T_ab(h_a))) − h_a||, both relative to ||h − mean||.
    """
    k = len(test)
    triples = list(permutations(range(k), 3))
    rng = np.random.default_rng(seed)
    if len(triples) > max_triples:
        triples = [triples[i] for i in rng.choice(len(triples), max_triples, replace=False)]
    comp, loop = [], []
    for a, b, c in triples:
        ha = test[a]
        ab = apply_affine(ha, *maps[(a, b)])
        abc = apply_affine(ab, *maps[(b, c)])
        ac = apply_affine(ha, *maps[(a, c)])
        den_c = np.sum((test[c] - test[c].mean(0)) ** 2)
        comp.append(np.sum((abc - ac) ** 2) / den_c)
        back = apply_affine(abc, *maps[(c, a)])
        loop.append(np.sum((back - ha) ** 2) / np.sum((ha - ha.mean(0)) ** 2))
    return {"composition_nmse_mean": float(np.mean(comp)), "composition_nmse_max": float(np.max(comp)),
            "loop_nmse_mean": float(np.mean(loop)), "loop_nmse_max": float(np.max(loop)), "triples": len(triples)}


def parameter_space_distances(brains: Sequence[Dict[str, np.ndarray]]) -> np.ndarray:
    """Relative L2 distance between flattened parameter vectors of brains."""
    vecs = [np.concatenate([v.reshape(-1) for _, v in sorted(b.items())]) for b in brains]
    k = len(vecs)
    D = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            D[i, j] = np.linalg.norm(vecs[i] - vecs[j]) / np.sqrt(np.linalg.norm(vecs[i]) * np.linalg.norm(vecs[j]))
    return D


def sample_brains(make_link: Callable[[Dict, int], object], train_fn: Callable, variations: List[Dict]) -> List[Dict]:
    """Train one brain per variation; returns dicts with config, link and history."""
    brains = []
    for var in variations:
        link = make_link(var, var.get("seed", 0))
        init_state = {k: v.copy() for k, v in link.state_dict().items()}
        hist = train_fn(link, var)
        brains.append({"config": var, "link": link, "history": hist, "init_state": init_state})
    return brains
