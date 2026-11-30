"""A system of learned links on an arbitrary directed graph of data nodes.

Every edge u → v carries a :class:`~creation.star.interlink.LinkNet` mapping
the standardised code of u to that of v.  Inference of a node from another
composes links along graph paths; several paths can be mean-pooled or
weighted by their validation errors.  This is the common substrate of the
Cross-DL ring, ring merging and the cross-backpropagation triangle.
"""
from __future__ import annotations

import itertools
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..autodiff import Tensor, no_grad
from ..autodiff import functional as F
from ..graph.cbg import Graph
from ..optim import make_optimizer, clip_grad_norm
from ..star.interlink import LinkNet


def nmse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.sum((pred.astype(np.float64) - target) ** 2) / np.sum(target.astype(np.float64) ** 2))


class GraphLinkSystem:
    def __init__(self, graph: Graph, codes: Dict[str, Dict[str, np.ndarray]], family: str = "mlp", hidden: int = 128,
                 seed: int = 0, lr: float = 2e-3):
        self.graph = graph
        self.codes = codes
        self.family, self.hidden = family, hidden
        self.rng = np.random.default_rng(seed)
        self.links: Dict[Tuple[str, str], LinkNet] = {}
        self.opts = {}
        self.lr = lr
        for (u, v) in graph.edges:
            self.add_link(u, v)
        self.n_train = len(codes[graph.nodes[0]]["train"])

    def add_link(self, u: str, v: str) -> None:
        if (u, v) in self.links:
            return
        d_in, d_out = self.codes[u]["train"].shape[1], self.codes[v]["train"].shape[1]
        link = LinkNet(self.family, d_in, d_out, hidden=self.hidden, rng=self.rng)
        self.links[(u, v)] = link
        self.opts[(u, v)] = make_optimizer("adam", link.parameters(), self.lr)

    # ------------------------------------------------------------ apply
    def apply(self, u: str, v: str, h: np.ndarray) -> np.ndarray:
        link = self.links[(u, v)]
        link.eval()
        with no_grad():
            out = np.concatenate([link(Tensor(h[i:i + 4096])).data for i in range(0, len(h), 4096)])
        link.train()
        return out

    def along(self, path: Sequence[str], split: str = "test", h0: Optional[np.ndarray] = None) -> np.ndarray:
        h = self.codes[path[0]][split] if h0 is None else h0
        for u, v in zip(path[:-1], path[1:]):
            h = self.apply(u, v, h)
        return h

    # ---------------------------------------------------------- training
    def link_step(self, u: str, v: str, idx: np.ndarray, clip: float = 5.0) -> float:
        link = self.links[(u, v)]
        loss = F.mse_loss(link(Tensor(self.codes[u]["train"][idx])), Tensor(self.codes[v]["train"][idx]))
        opt = self.opts[(u, v)]
        opt.zero_grad()
        loss.backward()
        clip_grad_norm(link.parameters(), clip)
        opt.step()
        return float(loss.data)

    def path_step(self, path: Sequence[str], idx: np.ndarray, hop_weight: float = 1.0, cycle_weight: float = 1.0,
                  clip: float = 5.0) -> float:
        """Circular / path backpropagation: compose links along ``path`` with a
        supervised loss at every hop (and a cycle-consistency loss if the path
        is closed); the gradient flows back through the whole chain."""
        h = Tensor(self.codes[path[0]]["train"][idx])
        total = None
        for u, v in zip(path[:-1], path[1:]):
            h = self.links[(u, v)](h)
            term = F.mse_loss(h, Tensor(self.codes[v]["train"][idx]))
            w = cycle_weight if (v == path[0] and len(path) > 2) else hop_weight
            term = F.mul(term, w)
            total = term if total is None else F.add(total, term)
        used = {(u, v) for u, v in zip(path[:-1], path[1:])}
        params = [p for e in used for p in self.links[e].parameters()]
        for e in used:
            self.links[e].zero_grad()
        total.backward()
        clip_grad_norm(params, clip)
        for e in used:
            self.opts[e].step()
        return float(total.data)

    def set_lr(self, lr: float) -> None:
        for opt in self.opts.values():
            opt.lr = lr

    def sample_idx(self, batch: int) -> np.ndarray:
        return self.rng.choice(self.n_train, size=batch, replace=False)

    # ----------------------------------------------------------- evaluate
    def link_errors(self, split: str = "test") -> Dict[Tuple[str, str], float]:
        return {(u, v): nmse(self.apply(u, v, self.codes[u][split]), self.codes[v][split]) for (u, v) in self.links}

    def shortest_paths(self, src: str, dst: str, limit: int = 16) -> List[List[str]]:
        """All shortest paths src → dst (BFS), at most ``limit``."""
        adj = {v: [] for v in self.graph.nodes}
        for (u, v) in self.links:
            adj[u].append(v)
        dist = {src: 0}
        parents = {src: []}
        q = deque([src])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    parents[v] = [u]
                    q.append(v)
                elif dist[v] == dist[u] + 1:
                    parents[v].append(u)
        if dst not in dist:
            return []
        paths = []

        def back(v, acc):
            if len(paths) >= limit:
                return
            if v == src:
                paths.append([src] + acc[::-1])
                return
            for p in parents[v]:
                back(p, acc + [v])

        back(dst, [])
        return paths

    def infer(self, src: str, dst: str, split: str = "test", mode: str = "pool") -> Tuple[np.ndarray, Dict]:
        """Infer dst from src along shortest paths; ``mode`` ∈ {first, pool}."""
        paths = self.shortest_paths(src, dst)
        if not paths:
            raise ValueError(f"no path {src} → {dst}")
        preds = [self.along(p, split) for p in (paths[:1] if mode == "first" else paths)]
        return np.mean(preds, axis=0), {"paths": paths, "hops": len(paths[0]) - 1}

    def all_pairs(self, split: str = "test", mode: str = "pool") -> Dict[str, object]:
        names = self.graph.nodes
        n = len(names)
        E = np.full((n, n), np.nan)
        H = np.zeros((n, n), dtype=int)
        for i, j in itertools.permutations(range(n), 2):
            pred, info = self.infer(names[i], names[j], split, mode)
            E[i, j] = nmse(pred, self.codes[names[j]][split])
            H[i, j] = info["hops"]
        return {"names": names, "nmse": E, "hops": H}
