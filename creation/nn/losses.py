"""Loss functions (thin wrappers with consistent naming)."""
from __future__ import annotations

import numpy as np

from ..autodiff import functional as F
from ..autodiff.tensor import Tensor, as_tensor


def mse(pred, target) -> Tensor:
    return F.mse_loss(pred, target)


def nmse(pred, target) -> Tensor:
    return F.nmse(pred, target)


def huber(pred, target, delta: float = 1.0) -> Tensor:
    return F.huber_loss(pred, target, delta)


def cross_entropy(logits, targets) -> Tensor:
    return F.cross_entropy(logits, targets)


def cosine(pred, target) -> Tensor:
    return F.sub(1.0, F.mean(F.cosine_similarity(pred, target)))


def gaussian_nll(mean, log_var, target) -> Tensor:
    """0.5 * [log σ² + (x − μ)² / σ²] averaged over all entries."""
    target = as_tensor(target)
    diff = F.sub(target, mean)
    return F.mean(F.mul(0.5, F.add(log_var, F.div(F.square(diff), F.exp(log_var)))))


def variance_floor_penalty(h, floor: float = 0.1) -> Tensor:
    """Penalise representation collapse: mean relu(floor − std_j(h))."""
    std = F.sqrt(F.add(F.var(h, axis=0), 1e-6))
    return F.mean(F.relu(F.sub(floor, std)))


LOSSES = {"mse": mse, "nmse": nmse, "huber": huber, "cosine": cosine}


def numpy_nmse(pred: np.ndarray, target: np.ndarray, mean: np.ndarray = None) -> float:
    """NMSE = Σ||pred − target||² / Σ||target − mean||²  (= 1 − R²)."""
    pred = np.asarray(pred, dtype=np.float64).reshape(len(pred), -1)
    target = np.asarray(target, dtype=np.float64).reshape(len(target), -1)
    mu = target.mean(axis=0, keepdims=True) if mean is None else np.asarray(mean, dtype=np.float64).reshape(1, -1)
    num = np.sum((pred - target) ** 2)
    den = np.sum((target - mu) ** 2)
    return float(num / max(den, 1e-30))
