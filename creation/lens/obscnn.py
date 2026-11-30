"""obs-CNN: iterated single-layer convolutional decomposition of an observation.

"State start s0: observation D.

    D ↦ (D_1, …, D_k) ↦ (D_11, …, D_1k, …, D_k1, …, D_kk) ↦ … ↦ "CombPer"((D_{i1…in}))
      ↦ "CombPer"((L_{i1…in}))

Note that D is indexable to an order that is exponential to the amount of
applications of obs-CNN … Vision-entanglement: choose D_m with
m := argmin_ij D_data … continue the procedure of data-point-entanglement until
pre-defined threshold reached."

The obs-CNN_{D_f} is one convolutional layer with k filters (e.g. the first
layer of a trained intralink encoder).  Applying it to every map of the
previous level gives k^n maps at level n (the CombPer index set).  The loss
configuration L_{ij} compares maps pairwise; its off-diagonal maximum
correlation measures the data-point entanglement that decides when to stop.
"""
from __future__ import annotations

from itertools import product
from typing import Dict, List, Sequence

import numpy as np

from ..autodiff import Tensor, no_grad
from ..autodiff import functional as F


class ObsCNN:
    def __init__(self, filters: np.ndarray, bias: np.ndarray = None, padding: int = None, activation: str = "leaky_relu"):
        """``filters`` has shape (k, 1, kh, kw) or (k, C, kh, kw) (only the first input channel is used)."""
        self.filters = np.asarray(filters[:, :1], dtype=np.float32)
        self.k = len(self.filters)
        self.bias = np.zeros(self.k, dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32)
        self.padding = self.filters.shape[-1] // 2 if padding is None else padding
        self.activation = activation

    @classmethod
    def gabor(cls, k: int = 4, size: int = 5, seed: int = 0) -> "ObsCNN":
        """A fixed bank of oriented Gabor filters (a hand-made 'lens')."""
        ys, xs = np.mgrid[-(size // 2):size // 2 + 1, -(size // 2):size // 2 + 1]
        bank = []
        for i in range(k):
            th = np.pi * i / k
            xr = xs * np.cos(th) + ys * np.sin(th)
            g = np.exp(-(xs ** 2 + ys ** 2) / (2 * (size / 3.0) ** 2)) * np.cos(2 * np.pi * xr / size)
            bank.append(g - g.mean())
        return cls(np.asarray(bank)[:, None])

    def apply(self, maps: np.ndarray) -> np.ndarray:
        """maps (M, H, W) → (M·k, H, W): the obs-CNN applied to every map."""
        x = Tensor(maps[:, None].astype(np.float32))
        with no_grad():
            y = F.conv2d(x, Tensor(self.filters), Tensor(self.bias), stride=1, padding=self.padding)
            y = F.activation(self.activation)(y).data
        return y.reshape(-1, y.shape[-2], y.shape[-1])

    def decompose(self, image: np.ndarray, levels: int) -> List[np.ndarray]:
        """Level n holds k^n maps indexed by tuples (i1, …, in) in lexicographic order."""
        out, cur = [], image[None].astype(np.float32)
        for _ in range(levels):
            cur = self.apply(cur)
            out.append(cur)
        return out

    @staticmethod
    def index_tuples(k: int, level: int) -> List[tuple]:
        return list(product(range(1, k + 1), repeat=level))

    @staticmethod
    def loss_matrix(maps: np.ndarray) -> np.ndarray:
        """L_ij = NMSE between standardised maps i and j (0 on the diagonal)."""
        Z = maps.reshape(len(maps), -1).astype(np.float64)
        Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-8)
        G = Z @ Z.T / Z.shape[1]
        return np.clip(2.0 - 2.0 * G, 0.0, None)

    @staticmethod
    def entanglement(maps: np.ndarray) -> float:
        """Maximum absolute off-diagonal correlation between maps."""
        Z = maps.reshape(len(maps), -1).astype(np.float64)
        Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-8)
        C = Z @ Z.T / Z.shape[1]
        np.fill_diagonal(C, 0.0)
        return float(np.max(np.abs(C)))

    def until_threshold(self, image: np.ndarray, threshold: float, max_levels: int = 4) -> Dict[str, object]:
        """Decompose until the data-point entanglement drops below ``threshold``."""
        levels = self.decompose(image, max_levels)
        ent = [self.entanglement(m) for m in levels]
        stop = next((i + 1 for i, e in enumerate(ent) if e < threshold), max_levels)
        return {"entanglement": ent, "stop_level": stop, "maps": [len(m) for m in levels]}

    def state(self, image: np.ndarray, levels: int = 2) -> np.ndarray:
        """State vector s = upper triangles of the level loss matrices (for NavigatorDRL)."""
        parts = []
        for m in self.decompose(image, levels):
            L = self.loss_matrix(m)
            parts.append(L[np.triu_indices(len(L), 1)])
        return np.concatenate(parts).astype(np.float32)

    def vision_entanglement_choice(self, image: np.ndarray, level: int = 1) -> Dict[str, object]:
        """m := argmin_{i≠j} L_ij — the most entangled pair of maps."""
        maps = self.decompose(image, level)[-1]
        L = self.loss_matrix(maps)
        np.fill_diagonal(L, np.inf)
        i, j = np.unravel_index(np.argmin(L), L.shape)
        tuples = self.index_tuples(self.k, level)
        return {"pair": (tuples[i], tuples[j]), "loss": float(L[i, j])}
