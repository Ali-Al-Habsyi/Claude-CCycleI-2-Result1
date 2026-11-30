"""DLClusterSystem: hierarchical interlinking of many data nodes.

"In spaces of data that have been constructed by collecting realizations,
dataspace distance is first defined" — here the distance between two nodes is
learned from how well each predicts the other.  Agglomerative clustering of
that distance yields the merge tree (an H-tree when balanced), and every
internal vertex of the tree becomes an interlink node (Y-merge/Y-split
autoencoder of its children): learning up to the k-th order.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from ..autodiff import Tensor, no_grad
from ..optim import TrainConfig
from ..star.orders import MergeNode
from ..star.starsystemization import apply_affine, fit_ridge


def ridge_r2_matrix(codes: Dict[str, Dict[str, np.ndarray]], names: Sequence[str], ridge: float = 1e-3,
                    split: str = "test") -> np.ndarray:
    """R²[i, j] of the affine ridge predictor D_i → D_j (fast dataspace probe)."""
    n = len(names)
    R = np.eye(n)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                continue
            W, c = fit_ridge(codes[a]["train"], codes[b]["train"], ridge)
            pred = apply_affine(codes[a][split], W, c)
            Y = codes[b][split]
            R[i, j] = 1.0 - np.sum((pred - Y) ** 2) / np.sum((Y - Y.mean(0)) ** 2)
    return R


def dataspace_distance(R2: np.ndarray) -> np.ndarray:
    D = 1.0 - 0.5 * (np.clip(R2, 0, 1) + np.clip(R2, 0, 1).T)
    np.fill_diagonal(D, 0.0)
    return np.clip(D, 0.0, None)


def agglomerate(D: np.ndarray, method: str = "average") -> np.ndarray:
    return linkage(squareform(D, checks=False), method=method)


def cut(Z: np.ndarray, k: int) -> np.ndarray:
    return fcluster(Z, t=k, criterion="maxclust")


def adjusted_rand_index(a: Sequence[int], b: Sequence[int]) -> float:
    """Hubert–Arabie adjusted Rand index."""
    a, b = np.asarray(a), np.asarray(b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(table, (ai, bi), 1)
    comb = lambda x: x * (x - 1) / 2.0  # noqa: E731
    sum_cells = comb(table).sum()
    sum_a = comb(table.sum(1)).sum()
    sum_b = comb(table.sum(0)).sum()
    total = comb(len(a))
    expected = sum_a * sum_b / total
    maximum = 0.5 * (sum_a + sum_b)
    return float((sum_cells - expected) / (maximum - expected)) if maximum != expected else 1.0


def merges_from_linkage(Z: np.ndarray, n: int) -> List[Tuple[int, int, int, float]]:
    """(new_id, child_a, child_b, height) for every internal vertex (ids ≥ n)."""
    return [(n + k, int(row[0]), int(row[1]), float(row[2])) for k, row in enumerate(Z)]


class HierarchicalCluster:
    """Every internal vertex of the merge tree is a MergeNode over its children."""

    def __init__(self, names: Sequence[str], merges: List[Tuple[int, int, int, float]], d_code: int = 32,
                 hidden: int = 128, seed: int = 0):
        self.names = list(names)
        self.n = len(names)
        self.merges = merges
        self.d_code, self.hidden = d_code, hidden
        self.rng = np.random.default_rng(seed)
        self.nodes: Dict[int, MergeNode] = {}
        self.codes: Dict[int, Dict[str, np.ndarray]] = {}
        self.stats: Dict[int, Dict[str, float]] = {}
        self.children = {nid: (a, b) for nid, a, b, _h in merges}
        self.depth = {}

    def fit(self, codes: Dict[str, Dict[str, np.ndarray]], cfg: TrainConfig = None):
        from ..autodiff import functional as F
        from ..optim import train_loop
        cfg = cfg or TrainConfig(steps=1200, lr=2e-3, batch_size=256, eval_every=400, warmup=50)
        for i, name in enumerate(self.names):
            self.codes[i] = codes[name]
            self.depth[i] = 0
        for nid, a, b, _h in self.merges:
            ha, hb = self.codes[a], self.codes[b]
            node = MergeNode(ha["train"].shape[1], hb["train"].shape[1], self.d_code, self.hidden, rng=self.rng)
            tgt = {s: np.concatenate([ha[s], hb[s]], axis=1) for s in ("train", "val", "test")}

            def loss_fn(idx, node=node, ha=ha, hb=hb, tgt=tgt):
                _c, ra, rb = node(Tensor(ha["train"][idx]), Tensor(hb["train"][idx]))
                return F.mse_loss(F.concat([ra, rb], axis=-1), Tensor(tgt["train"][idx]))

            train_loop(node.parameters(), loss_fn, len(ha["train"]), cfg)
            self.nodes[nid] = node
            node.eval()
            with no_grad():
                raw = {s: node.encode(Tensor(ha[s]), Tensor(hb[s])).data for s in ("train", "val", "test")}
            node.train()
            mu, sd = raw["train"].mean(0), raw["train"].std(0) + 1e-6
            self.codes[nid] = {s: ((r - mu) / sd).astype(np.float32) for s, r in raw.items()}
            self.depth[nid] = 1 + max(self.depth[a], self.depth[b])
            self._norm = getattr(self, "_norm", {})
            self._norm[nid] = (mu, sd)
        return self

    def _decode_children(self, nid: int, code_std: np.ndarray):
        mu, sd = self._norm[nid]
        raw = code_std * sd + mu
        node = self.nodes[nid]
        node.eval()
        with no_grad():
            out = node.split(Tensor(raw.astype(np.float32))).data
        node.train()
        return out[:, :node.d_a], out[:, node.d_a:]

    def reconstruct_from(self, nid: int, split: str = "test") -> Dict[int, np.ndarray]:
        """Decode a vertex's code top-down into all leaves below it."""
        out = {}
        stack = [(nid, self.codes[nid][split])]
        while stack:
            v, code = stack.pop()
            if v < self.n:
                out[v] = code
                continue
            a, b = self.children[v]
            ca, cb = self._decode_children(v, code)
            stack += [(a, ca), (b, cb)]
        return out

    def ancestors(self, leaf: int) -> List[int]:
        parent = {}
        for nid, a, b, _h in self.merges:
            parent[a] = nid
            parent[b] = nid
        chain, v = [], leaf
        while v in parent:
            v = parent[v]
            chain.append(v)
        return chain

    def retention_by_order(self, split: str = "test") -> Dict[int, float]:
        """Mean NMSE of reconstructing a leaf code from its k-th ancestor (k = 1, 2, …)."""
        per_k: Dict[int, List[float]] = {}
        cache = {}
        for leaf in range(self.n):
            for k, anc in enumerate(self.ancestors(leaf), start=1):
                if anc not in cache:
                    cache[anc] = self.reconstruct_from(anc, split)
                rec = cache[anc][leaf]
                y = self.codes[leaf][split]
                per_k.setdefault(k, []).append(float(np.sum((rec - y) ** 2) / np.sum(y ** 2)))
        return {k: float(np.mean(v)) for k, v in sorted(per_k.items())}
