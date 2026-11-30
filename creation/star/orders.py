"""Interlink orders: interlink nodes built from interlink nodes.

"D1^(0) := [D1^(−1) ↔ D2^(−1)], …, D1^(1) := [D1^(0) ↔ D2^(0)], … Higher
orders define deeper interlinks."  An interlink node [a ↔ b] is a Y-merge /
Y-split autoencoder: the parents' codes are concatenated (⊕), merged into one
code, and delegation-split back into the parents (inverse concatenation).
Levels are trained one after another ("interlink training follows intralink
training"), so the hierarchy is learned without any target labels.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..autodiff import Tensor, no_grad
from ..autodiff import functional as F
from ..graph.cbg import InterlinkLevel
from ..nn import MLP, Module
from ..optim import TrainConfig, train_loop


class MergeNode(Module):
    """[a ↔ b]: code = merge(h_a ⊕ h_b); (ĥ_a, ĥ_b) = split(code)."""

    def __init__(self, d_a: int, d_b: int, d_code: int, hidden: int = 128, rng=None):
        super().__init__()
        self.d_a, self.d_b = d_a, d_b
        self.merge = MLP([d_a + d_b, hidden, d_code], layernorm=True, rng=rng)
        self.split = MLP([d_code, hidden, d_a + d_b], layernorm=True, rng=rng)

    def encode(self, ha, hb):
        return self.merge(F.concat([ha, hb], axis=-1))

    def forward(self, ha, hb):
        code = self.encode(ha, hb)
        rec_a, rec_b = F.split(self.split(code), [self.d_a, self.d_b], axis=-1)
        return code, rec_a, rec_b


class InterlinkHierarchyModel:
    def __init__(self, levels: List[InterlinkLevel], d_code: int = 24, hidden: int = 128, seed: int = 0):
        self.levels = levels
        self.d_code, self.hidden, self.seed = d_code, hidden, seed
        self.nodes: Dict[str, MergeNode] = {}
        self.codes: Dict[str, Dict[str, np.ndarray]] = {}
        self.stats: Dict[str, Dict[str, float]] = {}

    def fit(self, base: Dict[str, Dict[str, np.ndarray]], cfg: Optional[TrainConfig] = None) -> Dict[str, float]:
        """``base`` maps every order-0 name to standardised codes per split."""
        cfg = cfg or TrainConfig(steps=1500, lr=2e-3, batch_size=256, eval_every=500, warmup=50)
        for name in self.levels[0].names:
            self.codes[name] = base[name]
        rng = np.random.default_rng(self.seed)
        for lvl in self.levels[1:]:
            prev = self.levels[lvl.order - 1].names
            for name, (a, b) in zip(lvl.names, lvl.parents):
                pa, pb = prev[a], prev[b]
                ha, hb = self.codes[pa], self.codes[pb]
                node = MergeNode(ha["train"].shape[1], hb["train"].shape[1], self.d_code, self.hidden, rng=rng)
                target = {s: np.concatenate([ha[s], hb[s]], axis=1) for s in ("train", "val", "test")}

                def loss_fn(idx, node=node, ha=ha, hb=hb, target=target):
                    _code, ra, rb = node(Tensor(ha["train"][idx]), Tensor(hb["train"][idx]))
                    return F.mse_loss(F.concat([ra, rb], axis=-1), Tensor(target["train"][idx]))

                def eval_fn(node=node, ha=ha, hb=hb, target=target):
                    rec = self._reconstruct(node, ha["val"], hb["val"])
                    return float(np.sum((rec - target["val"]) ** 2) / np.sum(target["val"] ** 2))

                hist = train_loop(node.parameters(), loss_fn, len(ha["train"]), cfg, eval_fn)
                self.nodes[name] = node
                codes = {s: self._encode(node, ha[s], hb[s]) for s in ("train", "val", "test")}
                mu, sd = codes["train"].mean(0), codes["train"].std(0) + 1e-6
                self.codes[name] = {s: ((c - mu) / sd).astype(np.float32) for s, c in codes.items()}
                rec = self._reconstruct(node, ha["test"], hb["test"])
                self.stats[name] = {"order": lvl.order, "recon_nmse_test": float(np.sum((rec - target["test"]) ** 2)
                                                                               / np.sum(target["test"] ** 2)),
                                    "val_curve_last": hist["val_loss"][-1]}
        return self.stats

    @staticmethod
    def _encode(node: MergeNode, ha: np.ndarray, hb: np.ndarray) -> np.ndarray:
        node.eval()
        with no_grad():
            out = node.encode(Tensor(ha), Tensor(hb)).data
        node.train()
        return out

    @staticmethod
    def _reconstruct(node: MergeNode, ha: np.ndarray, hb: np.ndarray) -> np.ndarray:
        node.eval()
        with no_grad():
            _c, ra, rb = node(Tensor(ha), Tensor(hb))
        node.train()
        return np.concatenate([ra.data, rb.data], axis=1)

    def features(self, split: str, max_order: int) -> np.ndarray:
        names = [n for lvl in self.levels[: max_order + 1] for n in lvl.names]
        return np.concatenate([self.codes[n][split] for n in names], axis=1)

    def count(self, max_order: int) -> int:
        return sum(len(lvl.names) for lvl in self.levels[: max_order + 1])
