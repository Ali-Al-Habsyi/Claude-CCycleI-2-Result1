"""Parameter audit: every learned parameter must differ from its start value.

For every parameter tensor the audit records the norm at initialisation and
after training, the relative change ||θ − θ0|| / max(||θ0||, ε), the fraction
of entries that moved, the effective rank and the largest singular value of
matrices.  A tensor is flagged ``unchanged`` if it (essentially) still holds
its start values.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .metrics import effective_rank


def audit(initial: Dict[str, np.ndarray], final: Dict[str, np.ndarray], model: str = "",
          rel_tol: float = 1e-3, entry_tol: float = 1e-7) -> List[Dict[str, object]]:
    rows = []
    for name, theta in final.items():
        theta = np.asarray(theta, dtype=np.float64)
        theta0 = np.asarray(initial[name], dtype=np.float64)
        delta = theta - theta0
        n0 = float(np.linalg.norm(theta0))
        n1 = float(np.linalg.norm(theta))
        rel = float(np.linalg.norm(delta) / max(n0, 1e-8)) if n0 > 1e-8 else float(np.linalg.norm(delta))
        moved = float(np.mean(np.abs(delta) > entry_tol * (1.0 + np.abs(theta0))))
        row = {"model": model, "name": name, "shape": list(theta.shape), "size": int(theta.size),
               "init_norm": n0, "final_norm": n1, "relative_change": rel, "fraction_moved": moved,
               "unchanged": bool(rel < rel_tol or moved < 0.5)}
        if theta.ndim == 2 and min(theta.shape) > 1:
            mat = theta
            row["effective_rank"] = effective_rank(mat)
            row["spectral_norm"] = float(np.linalg.norm(mat, 2))
            row["init_effective_rank"] = effective_rank(theta0)
        rows.append(row)
    return rows


def summarize_audit(rows: List[Dict[str, object]]) -> Dict[str, object]:
    sizes = np.array([r["size"] for r in rows])
    rel = np.array([r["relative_change"] for r in rows])
    moved = np.array([r["fraction_moved"] for r in rows])
    unchanged = [r for r in rows if r["unchanged"]]
    weighted_moved = float(np.sum(moved * sizes) / max(sizes.sum(), 1))
    return {
        "tensors": len(rows), "parameters": int(sizes.sum()), "unchanged_tensors": len(unchanged),
        "unchanged_names": [f"{r['model']}:{r['name']}" for r in unchanged][:20],
        "fraction_entries_moved": weighted_moved, "relative_change_min": float(rel.min()) if len(rel) else 0.0,
        "relative_change_median": float(np.median(rel)) if len(rel) else 0.0,
        "relative_change_max": float(rel.max()) if len(rel) else 0.0,
    }
