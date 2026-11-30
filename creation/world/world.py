"""The synthetic reality D_f and its data nodes {D_i}.

A world consists of G latent factor *groups* (each of dimension m) plus
private factors per node.  Data node D_i observes a subset S_i of the groups
through its lens; ``coverage[i, g] = 1`` iff g ∈ S_i.  Because each node sees
only part of the latent world, inferring a target node D_T requires
combining nodes whose coverage jointly contains S_T — the *combinatoric
integration* "D1 ← (D2, D3, …)" of the documents.  The known generative
process gives exact Bayes floors (Sobol total-effect indices of the factors
that the observed nodes cannot see).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .lenses import DEFAULT_SHAPES, make_lens

MODALITY_CYCLE = ("image", "spectrogram", "timeseries", "vector", "graph")


@dataclass
class NodeSpec:
    name: str
    modality: str
    groups: Tuple[int, ...]
    shape: Tuple[int, ...] = None
    private_dim: int = 2
    private_scale: float = 0.03
    noise_std: float = 0.02
    cost: float = 1.0

    def __post_init__(self):
        self.groups = tuple(int(g) for g in self.groups)
        self.shape = tuple(self.shape) if self.shape is not None else DEFAULT_SHAPES[self.modality]

    @property
    def dim(self) -> int:
        return int(np.prod(self.shape))


@dataclass
class WorldSpec:
    n_groups: int
    group_dim: int
    nodes: List[NodeSpec]
    seed: int = 0
    name: str = "world"
    group_levels: Dict[int, str] = field(default_factory=dict)
    entanglement: float = 0.25

    # ------------------------------------------------------------ factories
    @classmethod
    def default5(cls, seed: int = 7, group_dim: int = 1, entanglement: float = 0.25) -> "WorldSpec":
        """The DL-StarSystem of the fifth order (5 heterogeneous data nodes)."""
        nodes = [
            NodeSpec("D1", "image", (0, 1, 2), cost=1.0),
            NodeSpec("D2", "spectrogram", (1, 3, 4), cost=1.5),
            NodeSpec("D3", "timeseries", (0, 3, 5), cost=1.0),
            NodeSpec("D4", "vector", (2, 4, 5), cost=0.5),
            NodeSpec("D5", "graph", (0, 2, 4), cost=2.5),
        ]
        return cls(n_groups=6, group_dim=group_dim, nodes=nodes, seed=seed, name="star5", entanglement=entanglement)

    @classmethod
    def random(cls, n_nodes: int, groups_per_node: int = 3, n_groups: Optional[int] = None, group_dim: int = 3,
               modalities: Optional[Sequence[str]] = None, shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
               seed: int = 0, min_cover: int = 2) -> "WorldSpec":
        """A random world with ``n_nodes`` nodes; every group is seen by ≥ ``min_cover`` nodes."""
        rng = np.random.default_rng(seed)
        if n_groups is None:
            n_groups = max(groups_per_node + 1, int(round(n_nodes * groups_per_node / 2.5)))
        modalities = list(modalities) if modalities else list(MODALITY_CYCLE)
        best = None
        for _attempt in range(2000):
            cov = np.zeros((n_nodes, n_groups), dtype=int)
            for i in range(n_nodes):
                cov[i, rng.choice(n_groups, size=groups_per_node, replace=False)] = 1
            counts = cov.sum(0)
            if counts.min() >= min_cover:
                best = cov
                break
            # repair: move memberships from over-covered to under-covered groups
            for g in np.where(counts < min_cover)[0]:
                for _ in range(min_cover - counts[g]):
                    donors = [i for i in range(n_nodes) if cov[i, g] == 0 and
                              any(cov[i, h] and counts[h] > min_cover for h in range(n_groups))]
                    if not donors:
                        break
                    i = rng.choice(donors)
                    h = rng.choice([h for h in range(n_groups) if cov[i, h] and counts[h] > min_cover])
                    cov[i, h], cov[i, g] = 0, 1
                    counts = cov.sum(0)
            if counts.min() >= min_cover:
                best = cov
                break
        if best is None:
            raise RuntimeError("could not construct a valid random coverage")
        nodes = []
        for i in range(n_nodes):
            mod = modalities[i % len(modalities)]
            shape = (shapes or {}).get(mod, DEFAULT_SHAPES[mod])
            nodes.append(NodeSpec(f"D{i + 1}", mod, tuple(np.where(best[i])[0]), shape=shape,
                                  cost=float(np.round(rng.uniform(0.5, 2.5), 2))))
        return cls(n_groups=n_groups, group_dim=group_dim, nodes=nodes, seed=seed, name=f"random{n_nodes}")

    @classmethod
    def clustered(cls, n_clusters: int = 8, nodes_per_cluster: int = 4, own_groups: int = 3, group_dim: int = 2,
                  modalities: Sequence[str] = ("vector", "graph"), dim: int = 256, seed: int = 3) -> "WorldSpec":
        """Hierarchical world for the DLClusterSystem (H-tree ground truth).

        Groups: ``own_groups`` per cluster, one per cluster pair, one per
        cluster quad, …, and one global group.  A node sees two of its
        cluster's own groups and every ancestor group of its cluster.
        """
        groups = 0
        own = {}
        levels = {}
        for c in range(n_clusters):
            own[c] = list(range(groups, groups + own_groups))
            for g in own[c]:
                levels[g] = "cluster"
            groups += own_groups
        ancestors = {c: [] for c in range(n_clusters)}
        size, level = 2, 1
        while size <= n_clusters:
            for block in range(n_clusters // size):
                levels[groups] = f"level{level}"
                for c in range(block * size, (block + 1) * size):
                    ancestors[c].append(groups)
                groups += 1
            size *= 2
            level += 1
        nodes = []
        for c in range(n_clusters):
            for j in range(nodes_per_cluster):
                chosen = [own[c][j % own_groups], own[c][(j + 1) % own_groups]] + ancestors[c]
                mod = modalities[(c * nodes_per_cluster + j) % len(modalities)]
                nodes.append(NodeSpec(f"C{c}N{j}", mod, tuple(chosen), shape=(dim,), private_dim=1,
                                      private_scale=0.1, noise_std=0.02))
        return cls(n_groups=groups, group_dim=group_dim, nodes=nodes, seed=seed, name=f"cluster{len(nodes)}",
                   group_levels=levels)

    # ----------------------------------------------------------- utilities
    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def names(self) -> List[str]:
        return [n.name for n in self.nodes]

    def coverage(self) -> np.ndarray:
        cov = np.zeros((self.n_nodes, self.n_groups), dtype=int)
        for i, node in enumerate(self.nodes):
            cov[i, list(node.groups)] = 1
        return cov

    def to_dict(self) -> dict:
        d = asdict(self)
        d["group_levels"] = {str(k): v for k, v in self.group_levels.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "WorldSpec":
        nodes = [NodeSpec(**{**n, "groups": tuple(n["groups"]), "shape": tuple(n["shape"])}) for n in d["nodes"]]
        levels = {int(k): v for k, v in d.get("group_levels", {}).items()}
        return cls(d["n_groups"], d["group_dim"], nodes, d.get("seed", 0), d.get("name", "world"), levels,
                   d.get("entanglement", 0.25))


class World:
    """Instantiated reality: fixed random lenses for every node."""

    def __init__(self, spec: WorldSpec):
        self.spec = spec
        self.lenses = {}
        base = np.random.default_rng(spec.seed)
        for node in spec.nodes:
            node_rng = np.random.default_rng(base.integers(1 << 31))
            self.lenses[node.name] = make_lens(node.modality, [spec.group_dim] * len(node.groups), node.private_dim,
                                               shape=node.shape, entanglement=spec.entanglement, rng=node_rng)
        self.node_index = {n.name: i for i, n in enumerate(spec.nodes)}
        self._signal_std = {}

    # --------------------------------------------------------------- latent
    def sample_latents(self, n: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        z = rng.uniform(-1.0, 1.0, size=(n, self.spec.n_groups, self.spec.group_dim))
        xi = {node.name: rng.uniform(-1.0, 1.0, size=(n, node.private_dim)) for node in self.spec.nodes}
        return {"z": z, "xi": xi}

    def lens_input(self, name: str, z: np.ndarray, xi: np.ndarray) -> np.ndarray:
        node = self.spec.nodes[self.node_index[name]]
        visible = z[:, list(node.groups), :].reshape(len(z), -1)
        return np.concatenate([visible, node.private_scale * xi], axis=1)

    def render(self, name: str, z: np.ndarray, xi: np.ndarray) -> np.ndarray:
        """Noise-free observation of node ``name``."""
        return self.lenses[name](self.lens_input(name, z, xi))

    def signal_std(self, name: str) -> float:
        if name not in self._signal_std:
            lat = self.sample_latents(1024, np.random.default_rng(12345))
            x = self.render(name, lat["z"], lat["xi"][name])
            self._signal_std[name] = float(x.std())
        return self._signal_std[name]

    def observe(self, name: str, clean: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        node = self.spec.nodes[self.node_index[name]]
        noise = rng.normal(size=clean.shape) * node.noise_std * self.signal_std(name)
        return (clean + noise).astype(np.float32)

    def sample(self, n: int, seed: int = 0, nodes: Optional[Iterable[str]] = None) -> Dict[str, object]:
        rng = np.random.default_rng(seed)
        lat = self.sample_latents(n, rng)
        names = list(nodes) if nodes is not None else self.spec.names
        X = {}
        for name in names:
            X[name] = self.observe(name, self.render(name, lat["z"], lat["xi"][name]), rng)
        return {"z": lat["z"], "xi": lat["xi"], "X": X}

    # ---------------------------------------------------------- Bayes floor
    def _covered_groups(self, observed: Iterable[str]) -> set:
        covered = set()
        for name in observed:
            covered.update(self.spec.nodes[self.node_index[name]].groups)
        return covered

    def subset_floor(self, target: str, observed: Sequence[str], n: int = 2048, seed: int = 0) -> Dict[str, float]:
        """Lower bound on the NMSE of predicting ``target`` from ``observed`` nodes.

        Uses the Jansen estimator of the Sobol total-effect index of the
        latent inputs of the target that are *not* covered by the observed
        nodes (uncovered groups and the target's private factors), plus the
        observation-noise share.  Returns the components separately.
        """
        rng = np.random.default_rng(seed)
        node = self.spec.nodes[self.node_index[target]]
        A = self.sample_latents(n, rng)
        B = self.sample_latents(n, rng)
        fA = self.render(target, A["z"], A["xi"][target]).reshape(n, -1).astype(np.float64)
        fB = self.render(target, B["z"], B["xi"][target]).reshape(n, -1).astype(np.float64)
        both = np.concatenate([fA, fB])
        total_var = float(((both - both.mean(0)) ** 2).sum(1).mean())
        covered = self._covered_groups(observed)
        hidden_groups = [g for g in node.groups if g not in covered]
        zC = A["z"].copy()
        if hidden_groups:
            zC[:, hidden_groups, :] = B["z"][:, hidden_groups, :]
        xiC = B["xi"][target]  # the target's private factors are never observable
        fC = self.render(target, zC, xiC).reshape(n, -1).astype(np.float64)
        hidden_share = float(((fA - fC) ** 2).sum(1).mean() / (2.0 * total_var))
        noise_var = (node.noise_std * self.signal_std(target)) ** 2 * fA.shape[1]
        noise_share = float(noise_var / (total_var + noise_var))
        # private-only share (groups all covered) for decomposition
        fP = self.render(target, A["z"], B["xi"][target]).reshape(n, -1).astype(np.float64)
        private_share = float(((fA - fP) ** 2).sum(1).mean() / (2.0 * total_var))
        floor = hidden_share * (1 - noise_share) + noise_share
        return {"floor": floor, "hidden_share": hidden_share, "private_share": private_share,
                "noise_share": noise_share, "hidden_groups": hidden_groups}

    def group_sensitivity(self, target: str, n: int = 2048, seed: int = 1) -> Dict[str, float]:
        """First-order-style per-group variance shares (total-effect per group)."""
        rng = np.random.default_rng(seed)
        node = self.spec.nodes[self.node_index[target]]
        A, B = self.sample_latents(n, rng), self.sample_latents(n, rng)
        fA = self.render(target, A["z"], A["xi"][target]).reshape(n, -1).astype(np.float64)
        total_var = float(((fA - fA.mean(0)) ** 2).sum(1).mean())
        shares = {}
        for g in node.groups:
            zC = A["z"].copy()
            zC[:, g, :] = B["z"][:, g, :]
            fC = self.render(target, zC, A["xi"][target]).reshape(n, -1).astype(np.float64)
            shares[f"g{g}"] = float(((fA - fC) ** 2).sum(1).mean() / (2.0 * total_var))
        fP = self.render(target, A["z"], B["xi"][target]).reshape(n, -1).astype(np.float64)
        shares["private"] = float(((fA - fP) ** 2).sum(1).mean() / (2.0 * total_var))
        return shares


# ==========================================================================
# datasets
# ==========================================================================
class StarData:
    """Train/val/test arrays for every node, standardised with train statistics.

    Each node is centred per feature and scaled by one global standard
    deviation, so the NMSE of a prediction is invariant to the scaling.
    """

    def __init__(self, world: World, raw: Dict[str, Dict[str, np.ndarray]], latents: Dict[str, Dict[str, np.ndarray]]):
        self.world = world
        self.spec = world.spec
        self.names = world.spec.names
        self.raw = raw
        self.latents = latents
        self.mean, self.scale = {}, {}
        for name in self.names:
            train = raw["train"][name].reshape(len(raw["train"][name]), -1)
            self.mean[name] = train.mean(axis=0).astype(np.float32)
            self.scale[name] = float(train.std()) + 1e-8
        self._cache = {}

    @property
    def sizes(self) -> Dict[str, int]:
        return {split: len(next(iter(arrs.values()))) for split, arrs in self.raw.items()}

    def flat(self, name: str, split: str) -> np.ndarray:
        """Standardised, flattened data (n, d)."""
        key = (name, split)
        if key not in self._cache:
            x = self.raw[split][name].reshape(len(self.raw[split][name]), -1)
            self._cache[key] = ((x - self.mean[name]) / self.scale[name]).astype(np.float32)
        return self._cache[key]

    def shaped(self, name: str, split: str) -> np.ndarray:
        """Standardised data in the node's native shape."""
        shape = self.spec.nodes[self.world.node_index[name]].shape
        return self.flat(name, split).reshape((-1,) + tuple(shape))

    def nmse(self, name: str, pred_flat: np.ndarray, split: str = "test") -> float:
        target = self.flat(name, split)
        num = np.sum((pred_flat.reshape(target.shape).astype(np.float64) - target) ** 2)
        den = np.sum((target.astype(np.float64)) ** 2)  # train-mean centred
        return float(num / den)

    def per_sample_nmse(self, name: str, pred_flat: np.ndarray, split: str = "test") -> np.ndarray:
        target = self.flat(name, split).astype(np.float64)
        den = np.mean(np.sum(target ** 2, axis=1))
        return np.sum((pred_flat.reshape(target.shape) - target) ** 2, axis=1) / den

    def destandardize(self, name: str, flat: np.ndarray) -> np.ndarray:
        shape = self.spec.nodes[self.world.node_index[name]].shape
        return (flat * self.scale[name] + self.mean[name]).reshape((-1,) + tuple(shape))


def make_dataset(world: World, n_train: int = 20000, n_val: int = 2000, n_test: int = 2000, seed: int = 0,
                 cache_dir: Optional[str] = None) -> StarData:
    """Sample (or load from cache) the train/val/test splits of every node."""
    path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        tag = f"{world.spec.name}_e{world.spec.entanglement}_s{world.spec.seed}_{n_train}_{n_val}_{n_test}_{seed}.npz"
        path = os.path.join(cache_dir, tag)
        if os.path.exists(path):
            raw, latents = {}, {}
            with np.load(path) as data:
                for split in ("train", "val", "test"):
                    raw[split] = {name: data[f"{split}__{name}"] for name in world.spec.names}
                    latents[split] = {"z": data[f"{split}__z"]}
            return StarData(world, raw, latents)
    raw, latents = {}, {}
    for k, (split, n) in enumerate((("train", n_train), ("val", n_val), ("test", n_test))):
        sample = world.sample(n, seed=seed * 1000 + k + 1)
        raw[split] = sample["X"]
        latents[split] = {"z": sample["z"].astype(np.float32)}
    if path:
        payload = {}
        for split in raw:
            for name, arr in raw[split].items():
                payload[f"{split}__{name}"] = arr
            payload[f"{split}__z"] = latents[split]["z"]
        np.savez(path, **payload)
        with open(path.replace(".npz", ".json"), "w") as fh:
            json.dump(world.spec.to_dict(), fh)
    return StarData(world, raw, latents)


def all_subsets(items: Sequence[str], min_size: int = 1, max_size: Optional[int] = None) -> List[Tuple[str, ...]]:
    """CombPer: every non-empty subset (combination) of ``items``, by size."""
    max_size = len(items) if max_size is None else max_size
    out = []
    for k in range(min_size, max_size + 1):
        out.extend(combinations(items, k))
    return out
