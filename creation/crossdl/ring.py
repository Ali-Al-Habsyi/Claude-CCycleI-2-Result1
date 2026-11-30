"""The Cross-DL RING.

"The universe is embedded onto a ring that is CrossDL-ed and cross-
backpropagated … Backpropagation occurs in a circular fashion across the ring
… Clock, then StarShock, sure inner convergence … (Clock, hope for inner
convergence after M loops through clock, else hyperparametrization) …
StarShock by sampling in itself … Two belts, or rings can merge … First roam
around and pretrain every ring …, merge every ring and lay interlinks between
rings and retrain on all data."

Training schedules for the 2n directed links of an n-node ring:

* ``joint``     – every step updates all links (ordinary backpropagation)
* ``clock``     – links are updated one after another in clock order; M loops
* ``starshock`` – every step updates a random sample of links
* ``circular``  – every step composes the links around the whole ring from a
                  random start (both directions) with per-hop and cycle losses;
                  gradients flow around the ring (circular backpropagation)
"""
from __future__ import annotations

import time
from typing import Dict, List, Sequence

import numpy as np

from ..graph.cbg import Graph, merge_rings, ring_graph
from .linksystem import GraphLinkSystem, nmse


class CrossDLRing(GraphLinkSystem):
    def __init__(self, order: Sequence[str], codes, family: str = "mlp", hidden: int = 128, seed: int = 0,
                 lr: float = 2e-3):
        self.order = list(order)
        super().__init__(ring_graph(self.order), codes, family=family, hidden=hidden, seed=seed, lr=lr)

    def directed_links(self) -> List[tuple]:
        n = len(self.order)
        cw = [(self.order[i], self.order[(i + 1) % n]) for i in range(n)]
        ccw = [(v, u) for u, v in cw]
        return cw + ccw

    def train(self, schedule: str = "joint", steps: int = 2000, batch: int = 256, loops_M: int = 4,
              shock_fraction: float = 0.25, eval_every: int = 250, lr_decay: bool = True) -> Dict[str, list]:
        """``steps`` counts link updates divided by the number of links, so all
        schedules receive the same number of per-link gradient updates."""
        links = self.directed_links()
        n_links = len(links)
        total_updates = steps * n_links
        hist = {"updates": [], "mean_link_nmse": [], "time": []}
        t0 = time.time()
        updates = 0
        base = self.lr
        step = 0
        clock_pos = 0
        while updates < total_updates:
            frac = updates / total_updates
            if lr_decay:
                self.set_lr(base * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac))))
            if schedule == "joint":
                idx = self.sample_idx(batch)
                for (u, v) in links:
                    self.link_step(u, v, idx)
                updates += n_links
            elif schedule == "clock":
                # M consecutive mini-batch updates per link, then move the clock hand
                u, v = links[clock_pos % n_links]
                for _ in range(loops_M):
                    self.link_step(u, v, self.sample_idx(batch))
                updates += loops_M
                clock_pos += 1
            elif schedule == "starshock":
                k = max(1, int(round(shock_fraction * n_links)))
                chosen = self.rng.choice(n_links, size=k, replace=False)
                idx = self.sample_idx(batch)
                for c in chosen:
                    self.link_step(*links[c], idx)
                updates += k
            elif schedule == "circular":
                n = len(self.order)
                start = int(self.rng.integers(n))
                direction = 1 if self.rng.random() < 0.5 else -1
                path = [self.order[(start + direction * k) % n] for k in range(n + 1)]
                self.path_step(path, self.sample_idx(batch))
                updates += n
            else:
                raise ValueError(schedule)
            step += 1
            if step % max(1, eval_every) == 0 or updates >= total_updates:
                errs = self.link_errors("val")
                hist["updates"].append(updates)
                hist["mean_link_nmse"].append(float(np.mean(list(errs.values()))))
                hist["time"].append(time.time() - t0)
        self.set_lr(base)
        return hist

    def two_way(self, src: str, dst: str, split: str = "test", weights: str = "inverse_error") -> Dict[str, float]:
        """Infer dst from src clockwise, counter-clockwise and by combining both arcs."""
        n = len(self.order)
        i, j = self.order.index(src), self.order.index(dst)
        cw = [self.order[(i + k) % n] for k in range((j - i) % n + 1)]
        ccw = [self.order[(i - k) % n] for k in range((i - j) % n + 1)]
        p_cw, p_ccw = self.along(cw, split), self.along(ccw, split)
        y = self.codes[dst][split]
        e_cw, e_ccw = nmse(p_cw, y), nmse(p_ccw, y)
        if weights == "inverse_error":
            vcw, vccw = nmse(self.along(cw, "val"), self.codes[dst]["val"]), nmse(self.along(ccw, "val"), self.codes[dst]["val"])
            w = (1 / vcw) / (1 / vcw + 1 / vccw)
        else:
            w = 0.5
        e_both = nmse(w * p_cw + (1 - w) * p_ccw, y)
        return {"cw": e_cw, "ccw": e_ccw, "both": e_both, "hops_cw": len(cw) - 1, "hops_ccw": len(ccw) - 1,
                "weight_cw": float(w)}


def merged_ring_system(ring_a: Sequence[str], ring_b: Sequence[str], codes, mode: str = "bridge", n_links: int = 2,
                       family: str = "mlp", hidden: int = 128, seed: int = 0) -> GraphLinkSystem:
    g = merge_rings(ring_graph(ring_a), ring_graph(ring_b), mode=mode, n_links=n_links)
    return GraphLinkSystem(g, codes, family=family, hidden=hidden, seed=seed)


def train_all_links(system: GraphLinkSystem, steps: int, batch: int = 256, only: Sequence = None) -> None:
    links = list(only) if only is not None else list(system.links)
    base = system.lr
    for s in range(steps):
        system.set_lr(base * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * s / steps))))
        idx = system.sample_idx(batch)
        for (u, v) in links:
            system.link_step(u, v, idx)
    system.set_lr(base)
