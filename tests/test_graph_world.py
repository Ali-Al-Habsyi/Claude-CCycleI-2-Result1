"""Graph theory, symbolic algebra, the ▽-algebra, the world generator and math checks."""
import numpy as np
import pytest

from creation.graph import (SymbolicCosmos, complete_bidirectional_graph, cosmos_graph, doc_exact_cosmos_graph,
                            h_tree, interlink_hierarchy, line_graph, merge_rings, nabla, nabla_homomorphism_error,
                            nabla_properties, regular_line_graph_sequence, ring_graph, shortest_path_lengths,
                            verify_line_graph_sequence)
from creation.mathcheck import run_checks
from creation.world import World, WorldSpec, all_subsets


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_line_graph_formula_matches_construction(n):
    assert verify_line_graph_sequence(n, 3)


def test_only_k3_is_self_dual():
    for n in range(2, 8):
        lg = line_graph(complete_bidirectional_graph(n))
        assert lg.is_complete_bidirectional() == (n <= 3)
    seq = regular_line_graph_sequence(3, 10)
    assert all(s["vertices"] == 3 for s in seq)
    assert regular_line_graph_sequence(4, 3)[3]["vertices"] == 36


def test_interlink_hierarchy_topologies():
    names = [f"D{i}" for i in range(1, 6)]
    assert [len(l.names) for l in interlink_hierarchy(names, 4, "chain")] == [5, 4, 3, 2, 1]
    assert [len(l.names) for l in interlink_hierarchy(names, 4, "ring")] == [5, 5, 5, 5, 5]
    assert [len(l.names) for l in interlink_hierarchy(names[:4], 2, "complete")] == [4, 6, 12]


def test_doc_exact_and_symbolic_counts():
    g = doc_exact_cosmos_graph()
    assert len(g.edges) == 36 and g.n == 9
    c = SymbolicCosmos(g).counts()
    assert c["sensitivity_equations"] == 9 * 36
    assert SymbolicCosmos(cosmos_graph(5, 1)).counts()["matrices"] == 15 * 14


def test_rings_and_merging():
    r1, r2 = ring_graph(["a", "b", "c", "d"]), ring_graph(["e", "f", "g"])
    D = shortest_path_lengths(merge_rings(r1, r2, "bridge", 1))
    assert np.isfinite(D).all()
    eight = merge_rings(r1, ring_graph(["d", "x", "y"]), "shared", shared=("d", "d"))
    assert eight.n == 6
    assert len(h_tree(32)) == 5


def test_nabla_monoid():
    props = nabla_properties()
    assert props["associative"] and props["commutative_up_to_permutation_similarity"]
    assert not props["inverses_exist"]
    rng = np.random.default_rng(0)
    A1, A2 = rng.normal(size=(3, 3)) * 0.3, rng.normal(size=(2, 2)) * 0.3
    assert nabla_homomorphism_error(A1, rng.normal(size=3), A2, rng.normal(size=2)) < 1e-12
    assert nabla(A1, A2).shape == (5, 5)


def test_world_determinism_and_shapes():
    w1, w2 = World(WorldSpec.default5()), World(WorldSpec.default5())
    s1, s2 = w1.sample(16, seed=3), w2.sample(16, seed=3)
    for name in w1.spec.names:
        assert np.array_equal(s1["X"][name], s2["X"][name])
        assert s1["X"][name].shape[1:] == w1.spec.nodes[w1.node_index[name]].shape
    assert w1.spec.coverage().sum(0).min() >= 2


def test_bayes_floor_monotone_in_subsets():
    w = World(WorldSpec.default5())
    f_single = w.subset_floor("D1", ["D5"], n=512)["floor"]
    f_pair = w.subset_floor("D1", ["D2", "D5"], n=512)["floor"]
    assert f_pair < f_single
    assert len(all_subsets(["a", "b", "c", "d"])) == 15


def test_random_and_clustered_worlds():
    spec = WorldSpec.random(12, group_dim=1, seed=4)
    assert spec.coverage().sum(0).min() >= 2
    cl = WorldSpec.clustered(n_clusters=4, nodes_per_cluster=4, group_dim=1)
    assert cl.n_nodes == 16


def test_math_checks_pass():
    r = run_checks()
    assert r["all_passed"]
    assert len(r["errata"]) >= 3
