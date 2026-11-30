"""Graph theory of DL-StarSystems.

* complete bidirectional graphs (CBG) — "DL-StarSystem of the n-th order"
* the vertex–edge swap (line graph) — how interlinks of order k+1 arise from
  the links of order k
* interlink hierarchies with chain / ring / complete pairing topologies
* H-trees (hierarchical pairings, "learning to the k-th order"), rings,
  ring merging (figure-eight, bridges, interlinks)
* the ▽-algebra of merging star systems (block-diagonal direct sums)
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Graph:
    nodes: List[str]
    edges: List[Tuple[str, str]]  # directed edges (u, v) meaning u → v
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.nodes)

    def index(self) -> Dict[str, int]:
        return {v: i for i, v in enumerate(self.nodes)}

    def adjacency(self) -> np.ndarray:
        idx = self.index()
        A = np.zeros((self.n, self.n), dtype=int)
        for u, v in self.edges:
            A[idx[u], idx[v]] = 1
        return A

    def undirected_edges(self) -> List[Tuple[str, str]]:
        seen, out = set(), []
        for u, v in self.edges:
            key = frozenset((u, v))
            if u != v and key not in seen:
                seen.add(key)
                out.append((u, v))
        return out

    def in_neighbors(self, v: str) -> List[str]:
        return [a for a, b in self.edges if b == v]

    def out_neighbors(self, v: str) -> List[str]:
        return [b for a, b in self.edges if a == v]

    def is_bidirectional(self) -> bool:
        es = set(self.edges)
        return all((v, u) in es for u, v in es)

    def is_complete_bidirectional(self) -> bool:
        A = self.adjacency()
        off = ~np.eye(self.n, dtype=bool)
        return bool(np.all(A[off] == 1) and np.all(np.diag(A) == 0))

    def degrees(self) -> np.ndarray:
        A = self.adjacency()
        return np.maximum(A, A.T).sum(1)

    def is_regular(self) -> bool:
        d = self.degrees()
        return bool(len(d) == 0 or np.all(d == d[0]))

    def to_networkx(self):
        import networkx as nx
        g = nx.DiGraph()
        g.add_nodes_from(self.nodes)
        g.add_edges_from(self.edges)
        return g


# --------------------------------------------------------------------------
# complete bidirectional graphs and the vertex–edge swap
# --------------------------------------------------------------------------
def complete_bidirectional_graph(n: int, names: Optional[Sequence[str]] = None) -> Graph:
    names = list(names) if names is not None else [f"D{i + 1}" for i in range(n)]
    edges = [(u, v) for u in names for v in names if u != v]
    return Graph(names, edges, {"kind": "CBG", "order": n})


def line_graph(g: Graph, directed: bool = False, backtracking: bool = True) -> Graph:
    """Vertex–edge swap.  Undirected: vertices = undirected edges of g, two
    of them adjacent iff they share an endpoint.  Directed: vertices =
    directed edges, (u→v) → (v→w) (``backtracking=False`` excludes w = u)."""
    if not directed:
        und = g.undirected_edges()
        names = [f"[{u}↔{v}]" for u, v in und]
        edges = []
        for (i, (a, b)), (j, (c, d)) in itertools.combinations(enumerate(und), 2):
            if {a, b} & {c, d}:
                edges.append((names[i], names[j]))
                edges.append((names[j], names[i]))
        return Graph(names, edges, {"kind": "line", "parent_n": g.n})
    names = [f"[{u}→{v}]" for u, v in g.edges]
    edges = []
    for i, (a, b) in enumerate(g.edges):
        for j, (c, d) in enumerate(g.edges):
            if b == c and (backtracking or d != a):
                edges.append((names[i], names[j]))
    return Graph(names, edges, {"kind": "directed_line", "parent_n": g.n})


def regular_line_graph_sequence(n: int, k_max: int) -> List[Dict[str, int]]:
    """Exact |V|, |E| and degree of L^k(K_n) for k = 0..k_max.

    L of a d-regular graph with m edges is (2d − 2)-regular with m vertices,
    so V_{k+1} = V_k d_k / 2 and d_{k+1} = 2 d_k − 2 (exact big integers).
    """
    v, d = n, n - 1
    out = []
    for k in range(k_max + 1):
        e = v * d // 2
        out.append({"order": k, "vertices": v, "undirected_edges": e, "degree": d,
                    "complete": bool(d == v - 1), "directed_links": 2 * e})
        v, d = e, max(2 * d - 2, 0)
        if v == 0:
            out.append({"order": k + 1, "vertices": 0, "undirected_edges": 0, "degree": 0, "complete": True,
                        "directed_links": 0})
            break
    return out


def verify_line_graph_sequence(n: int, k_max: int) -> bool:
    """Build L^k(K_n) explicitly (small cases) and compare with the formula."""
    g = complete_bidirectional_graph(n)
    formula = regular_line_graph_sequence(n, k_max)
    for k in range(min(k_max, len(formula) - 1) + 1):
        if g.n != formula[k]["vertices"]:
            return False
        if g.n and int(g.degrees()[0]) != formula[k]["degree"]:
            return False
        if g.n == 0 or g.n > 400:
            break
        g = line_graph(g)
    return True


# --------------------------------------------------------------------------
# interlink hierarchies
# --------------------------------------------------------------------------
@dataclass
class InterlinkLevel:
    order: int
    names: List[str]
    parents: List[Tuple[int, int]]  # indices into the previous level (empty for order 0)


def interlink_hierarchy(names: Sequence[str], order: int, topology: str = "complete",
                        max_nodes: Optional[int] = None, rng: Optional[np.random.Generator] = None) -> List[InterlinkLevel]:
    """Build interlink nodes up to ``order``.

    * ``chain``    : D^(k)_i := [D^(k−1)_i ↔ D^(k−1)_{i+1}]  (pyramid, width −1 per order)
    * ``ring``     : as chain but cyclic (constant width → infinite interlinking)
    * ``complete`` : vertex–edge swap of the current level graph (line graph growth)
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    levels = [InterlinkLevel(0, list(names), [])]
    adjacency = {i: set(j for j in range(len(names)) if j != i) for i in range(len(names))}
    for k in range(1, order + 1):
        prev = levels[-1]
        m = len(prev.names)
        if topology == "chain":
            pairs = [(i, i + 1) for i in range(m - 1)]
        elif topology == "ring":
            pairs = [(i, (i + 1) % m) for i in range(m)] if m >= 3 else ([(0, 1)] if m == 2 else [])
        elif topology == "complete":
            pairs = sorted({(min(i, j), max(i, j)) for i in adjacency for j in adjacency[i]})
        else:
            raise ValueError(topology)
        if max_nodes is not None and len(pairs) > max_nodes:
            keep = sorted(rng.choice(len(pairs), size=max_nodes, replace=False))
            pairs = [pairs[i] for i in keep]
        if not pairs:
            break
        new_names = [f"[{prev.names[a]}↔{prev.names[b]}]" for a, b in pairs]
        levels.append(InterlinkLevel(k, new_names, pairs))
        # adjacency of the new level: line-graph adjacency (shared parent)
        adjacency = {i: set() for i in range(len(pairs))}
        for i, j in itertools.combinations(range(len(pairs)), 2):
            if set(pairs[i]) & set(pairs[j]):
                adjacency[i].add(j)
                adjacency[j].add(i)
    return levels


def hierarchy_leaf_sets(levels: List[InterlinkLevel]) -> List[List[frozenset]]:
    """For every interlink node, the set of order-0 nodes it ultimately covers."""
    sets = [[frozenset([i]) for i in range(len(levels[0].names))]]
    for lvl in levels[1:]:
        prev = sets[-1]
        sets.append([prev[a] | prev[b] for a, b in lvl.parents])
    return sets


def h_tree(n_leaves: int) -> List[List[Tuple[int, int]]]:
    """Balanced hierarchical pairing (the 32-node H-tree of the documents).

    Returns, per level, the list of merged index pairs into the previous
    level; an odd node is carried up unchanged as (i, i).
    """
    levels = []
    width = n_leaves
    while width > 1:
        pairs = [(i, i + 1) for i in range(0, width - 1, 2)]
        if width % 2:
            pairs.append((width - 1, width - 1))
        levels.append(pairs)
        width = len(pairs)
    return levels


# --------------------------------------------------------------------------
# rings and ring merging
# --------------------------------------------------------------------------
def ring_graph(names: Sequence[str], bidirectional: bool = True) -> Graph:
    names = list(names)
    n = len(names)
    edges = []
    for i in range(n):
        u, v = names[i], names[(i + 1) % n]
        edges.append((u, v))
        if bidirectional:
            edges.append((v, u))
    return Graph(names, edges, {"kind": "ring"})


def merge_rings(r1: Graph, r2: Graph, mode: str = "bridge", n_links: int = 1,
                shared: Optional[Tuple[str, str]] = None) -> Graph:
    """Merge two rings.

    * ``shared``   : identify node ``shared[1]`` of r2 with ``shared[0]`` of r1 (figure eight)
    * ``bridge``   : add bidirectional edges between ``n_links`` evenly spaced node pairs
    * ``complete`` : add all cross edges (dense interlinking between rings)
    """
    if mode == "shared":
        a, b = shared if shared else (r1.nodes[0], r2.nodes[0])
        rename = {v: (a if v == b else v) for v in r2.nodes}
        nodes = r1.nodes + [v for v in r2.nodes if v != b]
        edges = r1.edges + [(rename[u], rename[v]) for u, v in r2.edges]
        return Graph(nodes, edges, {"kind": "figure8"})
    edges = list(r1.edges) + list(r2.edges)
    if mode == "bridge":
        for k in range(n_links):
            u = r1.nodes[(k * len(r1.nodes)) // n_links]
            v = r2.nodes[(k * len(r2.nodes)) // n_links]
            edges += [(u, v), (v, u)]
    elif mode == "complete":
        for u in r1.nodes:
            for v in r2.nodes:
                edges += [(u, v), (v, u)]
    else:
        raise ValueError(mode)
    return Graph(r1.nodes + r2.nodes, edges, {"kind": f"merged-{mode}"})


def shortest_path_lengths(g: Graph) -> np.ndarray:
    """All-pairs hop distances (BFS)."""
    idx = g.index()
    n = g.n
    adj = [[] for _ in range(n)]
    for u, v in g.edges:
        adj[idx[u]].append(idx[v])
    dist = np.full((n, n), np.inf)
    for s in range(n):
        dist[s, s] = 0
        frontier = [s]
        while frontier:
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    if dist[s, v] == np.inf:
                        dist[s, v] = dist[s, u] + 1
                        nxt.append(v)
            frontier = nxt
    return dist


# --------------------------------------------------------------------------
# the ▽-algebra of star systems
# --------------------------------------------------------------------------
def nabla(*mats: np.ndarray) -> np.ndarray:
    """(A_1)_{k1} ▽ (A_2)_{k2} ▽ … = block-diagonal direct sum of dimension Σ k_i."""
    mats = [np.atleast_2d(m) if np.size(m) else np.zeros((0, 0)) for m in mats]
    n = int(sum(m.shape[0] for m in mats))
    out = np.zeros((n, n))
    o = 0
    for m in mats:
        k = m.shape[0]
        out[o:o + k, o:o + k] = m
        o += k
    return out


def commuting_permutation(k1: int, k2: int) -> np.ndarray:
    """Permutation P with P (A ▽ B) P^T = B ▽ A for A (k1×k1), B (k2×k2)."""
    perm = list(range(k1, k1 + k2)) + list(range(k1))
    return np.eye(k1 + k2)[perm]


def nabla_properties(rng: Optional[np.random.Generator] = None, trials: int = 20) -> Dict[str, object]:
    """Empirically and structurally characterise (G, ▽)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    assoc, comm_exact, comm_perm, identity = True, 0, True, True
    for _ in range(trials):
        k = rng.integers(1, 5, size=3)
        A, B, C = (rng.normal(size=(int(s), int(s))) for s in k)
        assoc &= np.allclose(nabla(nabla(A, B), C), nabla(A, nabla(B, C)))
        comm_exact += int(np.allclose(nabla(A, B), nabla(B, A))) if A.shape == B.shape else 0
        P = commuting_permutation(A.shape[0], B.shape[0])
        comm_perm &= np.allclose(P @ nabla(A, B) @ P.T, nabla(B, A))
        E = np.zeros((0, 0))
        identity &= np.allclose(nabla(A, E), A) and np.allclose(nabla(E, A), A)
    return {
        "associative": bool(assoc),
        "commutative_exactly_fraction": comm_exact / trials,
        "commutative_up_to_permutation_similarity": bool(comm_perm),
        "identity_element": "the empty 0×0 system" if identity else None,
        "inverses_exist": False,
        "inverse_argument": "dim(A ▽ B) = dim A + dim B ≥ dim A, so no B can return a non-empty A to the identity",
        "structure": "commutative monoid (up to isomorphism), not a group",
    }


def solve_linear_system(A: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Fixed point of x = A x + e, i.e. x = (I − A)^{-1} e (bootstrap loop limit)."""
    n = A.shape[0]
    return np.linalg.solve(np.eye(n) - A, e)


def nabla_homomorphism_error(A1, e1, A2, e2) -> float:
    """|| solve(A1 ▽ A2, e1 ⊕ e2) − solve(A1, e1) ⊕ solve(A2, e2) ||."""
    joint = solve_linear_system(nabla(A1, A2), np.concatenate([e1, e2]))
    separate = np.concatenate([solve_linear_system(A1, e1), solve_linear_system(A2, e2)])
    return float(np.max(np.abs(joint - separate)))


def count_combinatoric_integrations(n: int) -> Dict[str, int]:
    """Number of inference avenues for one target in an n-node star."""
    others = n - 1
    subsets = 2 ** others - 1
    # simple paths ending at the target that start anywhere (ordered sequences of distinct sources)
    paths = sum(math.perm(others, k) for k in range(1, others + 1))
    return {"nodes": n, "subsets": subsets, "simple_paths": paths, "directed_links": n * (n - 1)}
