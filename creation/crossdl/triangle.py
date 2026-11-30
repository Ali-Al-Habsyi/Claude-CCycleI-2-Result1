"""Cross-backpropagation on the triangle △(A, B, C).

"So, how to cross-backpropagate? One solution is given by A ↦ [B : C], B ↔ C.
… One solution is (A ↔ B) → (B ↔ C) → (C ↔ A) for full StarSymmetry.  Three
more solutions are A ↦ [B:C], B ↔ C;  B ↦ [A:C], A ↔ C;  C ↦ [A:B], A ↔ B.
The n²+n solutions for an n-star problem can be mean-pooled … A better way to
cross-backpropagate is sequential backpropagation."

Each *solution* yields a predictor for every directed pair (X → Y):

* ``cycle``   : (A↔B) → (B↔C) → (C↔A), pairs trained one after another (sequential)
* ``split_X`` : X ↦ [Y : Z] (one network, delegation-split output) plus Y ↔ Z
* ``joint``   : all six directed links trained simultaneously
* ``circular``: links trained through compositions around the triangle
* ``pool``    : the mean of all solutions' predictions for every pair
"""
from __future__ import annotations

import itertools
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..autodiff import Tensor, no_grad
from ..autodiff import functional as F
from ..graph.cbg import complete_bidirectional_graph
from ..optim import clip_grad_norm, make_optimizer
from ..star.interlink import LinkNet
from .linksystem import GraphLinkSystem, nmse


class SplitLink:
    """X ↦ [Y : Z]: one network whose output is delegation-split into Y and Z."""

    def __init__(self, x: str, y: str, z: str, codes, hidden: int, rng, lr: float):
        self.x, self.y, self.z = x, y, z
        self.codes = codes
        dy, dz = codes[y]["train"].shape[1], codes[z]["train"].shape[1]
        self.dy, self.dz = dy, dz
        self.net = LinkNet("mlp", codes[x]["train"].shape[1], dy + dz, hidden=hidden, rng=rng)
        self.opt = make_optimizer("adam", self.net.parameters(), lr)

    def step(self, idx: np.ndarray) -> float:
        out = self.net(Tensor(self.codes[self.x]["train"][idx]))
        py, pz = F.split(out, [self.dy, self.dz], axis=-1)
        loss = F.add(F.mse_loss(py, Tensor(self.codes[self.y]["train"][idx])),
                     F.mse_loss(pz, Tensor(self.codes[self.z]["train"][idx])))
        self.opt.zero_grad()
        loss.backward()
        clip_grad_norm(self.net.parameters(), 5.0)
        self.opt.step()
        return float(loss.data)

    def predict(self, split: str) -> Tuple[np.ndarray, np.ndarray]:
        self.net.eval()
        with no_grad():
            out = self.net(Tensor(self.codes[self.x][split])).data
        self.net.train()
        return out[:, :self.dy], out[:, self.dy:]


def _cosine_lr(base, step, total):
    return base * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * step / total)))


def run_triangle(codes, nodes: Sequence[str] = ("A", "B", "C"), steps: int = 1500, batch: int = 256,
                 hidden: int = 128, lr: float = 2e-3, seed: int = 0) -> Dict[str, object]:
    """Train every cross-backpropagation solution with the same per-link budget
    and evaluate all directed pairs on the test split."""
    A, B, C = nodes
    pairs = [(u, v) for u, v in itertools.permutations(nodes, 2)]
    rng = np.random.default_rng(seed)
    n = len(codes[A]["train"])
    preds: Dict[str, Dict[Tuple[str, str], np.ndarray]] = {}
    g = complete_bidirectional_graph(3, nodes)

    # --- joint: all six links simultaneously
    joint = GraphLinkSystem(g, codes, hidden=hidden, seed=seed, lr=lr)
    for s in range(steps):
        joint.set_lr(_cosine_lr(lr, s, steps))
        idx = rng.choice(n, batch, replace=False)
        for e in pairs:
            joint.link_step(*e, idx)
    preds["joint"] = {e: joint.apply(*e, codes[e[0]]["test"]) for e in pairs}

    # --- cycle: (A↔B) → (B↔C) → (C↔A), sequential blocks, several rounds
    cyc = GraphLinkSystem(g, codes, hidden=hidden, seed=seed + 1, lr=lr)
    rounds = 4
    block = steps // rounds
    order = [(A, B), (B, C), (C, A)]
    s_global = 0
    for _r in range(rounds):
        for (u, v) in order:
            for _ in range(block):
                cyc.set_lr(_cosine_lr(lr, s_global, steps * 3))
                idx = rng.choice(n, batch, replace=False)
                cyc.link_step(u, v, idx)
                cyc.link_step(v, u, idx)
                s_global += 1
    preds["cycle"] = {e: cyc.apply(*e, codes[e[0]]["test"]) for e in pairs}

    # --- split solutions X ↦ [Y:Z], Y ↔ Z
    for x in nodes:
        y, z = [m for m in nodes if m != x]
        sl = SplitLink(x, y, z, codes, hidden, rng, lr)
        yz = GraphLinkSystem(complete_bidirectional_graph(2, [y, z]), codes, hidden=hidden, seed=seed + 7, lr=lr)
        for s in range(steps):
            sl.opt.lr = _cosine_lr(lr, s, steps)
            yz.set_lr(_cosine_lr(lr, s, steps))
            idx = rng.choice(n, batch, replace=False)
            sl.step(idx)
            yz.link_step(y, z, idx)
            yz.link_step(z, y, idx)
        py, pz = sl.predict("test")
        p = {(x, y): py, (x, z): pz, (y, z): yz.apply(y, z, codes[y]["test"]), (z, y): yz.apply(z, y, codes[z]["test"])}
        # a split solution X ↦ [Y:Z], Y ↔ Z covers four of the six directed pairs;
        # Y → X and Z → X are covered by the other solutions in the pool
        preds[f"split_{x}"] = p

    # --- circular: compose around the triangle in both directions
    circ = GraphLinkSystem(g, codes, hidden=hidden, seed=seed + 3, lr=lr)
    for s in range(steps):
        circ.set_lr(_cosine_lr(lr, s, steps))
        idx = rng.choice(n, batch, replace=False)
        start = nodes[s % 3]
        others = [m for m in nodes if m != start]
        if (s // 3) % 2:
            others = others[::-1]
        circ.path_step([start, others[0], others[1], start], idx)
    preds["circular"] = {e: circ.apply(*e, codes[e[0]]["test"]) for e in pairs}

    # --- evaluation and mean pooling over all solutions that cover a pair
    table = {}
    for name, p in preds.items():
        table[name] = {f"{u}->{v}": nmse(p[(u, v)], codes[v]["test"]) for (u, v) in pairs if (u, v) in p}
    pooled = {}
    for (u, v) in pairs:
        stack = [p[(u, v)] for p in preds.values() if (u, v) in p]
        pooled[f"{u}->{v}"] = nmse(np.mean(stack, axis=0), codes[v]["test"])
        pooled[f"{u}->{v}#solutions"] = len(stack)
    table["pool"] = {k: v for k, v in pooled.items() if "#" not in k}
    means = {name: float(np.mean([v for k, v in t.items()])) for name, t in table.items()}
    return {"table": table, "means": means, "solutions_per_pair": {k: v for k, v in pooled.items() if "#" in k}}
