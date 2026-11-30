"""Evaluation metrics and statistics."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy import stats


def nmse(pred: np.ndarray, target: np.ndarray, center: bool = True) -> float:
    pred = np.asarray(pred, dtype=np.float64).reshape(len(pred), -1)
    target = np.asarray(target, dtype=np.float64).reshape(len(target), -1)
    ref = target - target.mean(0) if center else target
    return float(np.sum((pred - target) ** 2) / np.sum(ref ** 2))


def r2(pred: np.ndarray, target: np.ndarray) -> float:
    return 1.0 - nmse(pred, target)


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Dict[str, float]:
    v = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)])
    return {"mean": float(v.mean()), "lo": float(np.quantile(means, alpha / 2)), "hi": float(np.quantile(means, 1 - alpha / 2))}


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Mean of (a − b) with a bootstrap CI and the fraction of resamples ≤ 0 (one-sided p)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = a - b
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(len(d), size=len(d))].mean() for _ in range(n_boot)])
    return {"mean_diff": float(d.mean()), "lo": float(np.quantile(means, 0.025)), "hi": float(np.quantile(means, 0.975)),
            "p_le_zero": float(np.mean(means <= 0))}


def spearman(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    r = stats.spearmanr(x, y)
    return {"rho": float(r.statistic), "p": float(r.pvalue)}


def pearson(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    r = stats.pearsonr(x, y)
    return {"r": float(r.statistic), "p": float(r.pvalue)}


def effective_rank(M: np.ndarray) -> float:
    """exp(entropy of normalised singular values) (Roy & Vetterli 2007)."""
    s = np.linalg.svd(np.asarray(M, dtype=np.float64), compute_uv=False)
    s = s[s > 1e-12]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def participation_ratio(X: np.ndarray) -> float:
    lam = np.linalg.eigvalsh(np.cov(np.asarray(X, dtype=np.float64).T))
    lam = np.clip(lam, 0, None)
    return float(lam.sum() ** 2 / np.sum(lam ** 2))


def spectral_norm(M: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(M, dtype=np.float64), 2))


def principal_angles(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Principal angles (degrees) between the column spaces of A and B."""
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    s = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), -1, 1)
    return np.degrees(np.arccos(s))


def summarize(values: Sequence[float]) -> Dict[str, float]:
    v = np.asarray(values, dtype=np.float64)
    return {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "max": float(v.max()),
            "median": float(np.median(v))}
