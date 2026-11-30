"""DLCosmos derivatives: adjoint vs. forward-mode (InnerConvergence) vs. finite
differences, worm BPTT, consistency gradients, closed form, Gauss–Newton."""
import numpy as np
import pytest

from creation.cosmos import DLCosmos, sample_worm, worm_forward_backward
from creation.graph import cosmos_graph, doc_exact_cosmos_graph


def make_doc_cosmos(aggregator="concat", act_data="tanh", seed=0, scale=0.5):
    g = doc_exact_cosmos_graph()
    dims = {v: 6 for v in g.nodes}
    acts = {v: act_data for v in g.nodes}
    return DLCosmos(g, dims, acts, aggregator=aggregator, init_scale=scale, seed=seed)


def task(cosmos, B=5, seed=1, observed=("A", "C", "G", "H")):
    rng = np.random.default_rng(seed)
    obs = {v: rng.normal(size=(B, cosmos.dims[v])) * 0.7 for v in observed}
    U = [v for v in cosmos.nodes if v not in obs]
    targets = {"E": rng.normal(size=(B, cosmos.dims["E"])) * 0.5, "I": rng.normal(size=(B, cosmos.dims["I"])) * 0.5}
    return obs, U, targets


def fd_grad(cosmos, f, eps=1e-6, max_entries=60, seed=0):
    vec = cosmos.get_vector()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(vec), size=min(max_entries, len(vec)), replace=False)
    out = np.zeros(len(idx))
    for k, i in enumerate(idx):
        v2 = vec.copy()
        v2[i] += eps
        cosmos.set_vector(v2)
        fp = f()
        v2[i] -= 2 * eps
        cosmos.set_vector(v2)
        fm = f()
        out[k] = (fp - fm) / (2 * eps)
    cosmos.set_vector(vec)
    return idx, out


def test_doc_exact_parameter_count():
    c = make_doc_cosmos()
    assert len(c.W) == 36  # the document lists 31 and omits M_FA … M_FE


@pytest.mark.parametrize("aggregator", ["concat", "sum"])
def test_implicit_gradient_matches_finite_differences(aggregator):
    c = make_doc_cosmos(aggregator)
    obs, U, targets = task(c)

    def loss():
        X, info = c.solve(obs, U, tol=1e-13, max_iter=5000)
        assert info["converged"]
        return c.loss(X, targets)[0]

    L, grads, X, info = c.implicit_gradient(obs, U, targets, tol=1e-13, max_iter=5000, adjoint_tol=1e-14)
    gvec = c.grads_to_vector(grads)
    idx, num = fd_grad(c, loss)
    assert np.max(np.abs(gvec[idx] - num)) < 1e-7 * max(1.0, np.max(np.abs(num)))


def test_inner_convergence_forward_mode_matches_adjoint():
    c = make_doc_cosmos()
    obs, U, targets = task(c)
    rng = np.random.default_rng(3)
    dW = {k: rng.normal(size=p.data.shape) for k, p in c.W.items()}
    db = {v: rng.normal(size=p.data.shape) for v, p in c.b.items()}
    dd, info = c.directional_derivative(obs, U, targets, dW, db)
    _L, grads, _X, _ = c.implicit_gradient(obs, U, targets, tol=1e-13, max_iter=5000, adjoint_tol=1e-14)
    dot = sum(np.sum(grads["W"].get(k, 0.0) * dW[k]) for k in dW) + sum(np.sum(grads["b"].get(v, 0.0) * db[v]) for v in db)
    assert abs(dd - dot) < 1e-8 * max(1.0, abs(dot))
    assert info["iterations"] > 1


@pytest.mark.parametrize("loops", [True, False])
def test_worm_bptt_matches_finite_differences(loops):
    c = make_doc_cosmos(scale=0.8)
    obs, U, targets = task(c)
    worm = sample_worm(c, 15, np.random.default_rng(7), loops=loops) + ["E", "I"]

    def loss():
        return worm_forward_backward(c, obs, U, targets, worm, damping=0.7, compute_grads=False)[0]

    L, grads, _X, _n = worm_forward_backward(c, obs, U, targets, worm, damping=0.7)
    gvec = c.grads_to_vector(grads)
    idx, num = fd_grad(c, loss)
    assert np.max(np.abs(gvec[idx] - num)) < 1e-7 * max(1.0, np.max(np.abs(num)))


def test_consistency_gradient():
    c = make_doc_cosmos()
    rng = np.random.default_rng(4)
    X = {v: np.tanh(rng.normal(size=(7, c.dims[v]))) for v in c.nodes}

    def loss():
        return c.consistency(X, grads=False)[0]

    _L, grads = c.consistency(X)
    gvec = c.grads_to_vector(grads)
    idx, num = fd_grad(c, loss)
    assert np.max(np.abs(gvec[idx] - num)) < 1e-8 * max(1.0, np.max(np.abs(num)))


def test_closed_form_matches_iteration():
    g = cosmos_graph(3, 1)
    dims = {v: 4 for v in g.nodes}
    c = DLCosmos(g, dims, {v: "identity" for v in g.nodes}, aggregator="sum", init_scale=0.3, seed=2)
    c.enforce_contraction(0.8)
    rng = np.random.default_rng(1)
    obs = {"D1": rng.normal(size=(9, 4))}
    U = [v for v in g.nodes if v != "D1"]
    X, info = c.solve(obs, U, tol=1e-14, max_iter=10000)
    closed = c.closed_form_linear(obs, U)
    assert info["converged"]
    for v in U:
        assert np.allclose(X[v], closed[v], atol=1e-10)


def test_gauss_newton_and_isolation_reduce_consistency():
    c = make_doc_cosmos()
    rng = np.random.default_rng(5)
    X = {v: np.tanh(rng.normal(size=(200, c.dims[v]))) for v in c.nodes}
    teacher = make_doc_cosmos(seed=9, scale=1.0)
    X["A"] = teacher.F(X, "A")
    before = float(np.mean((c.F(X, "A") - X["A"]) ** 2))
    after = c.gauss_newton_node(X, "A", iters=4)
    assert after < 0.05 * before
    X["C"] = teacher.F(X, "C")
    err = [c.isolate_link_least_squares(X, u, "C") for u in c.in_nb["C"]]
    assert max(err) < 1e-6


def test_latent_relaxation_gradient_and_effect():
    """relax_latents descends the consistency energy with the exact gradient and gives the
    links into latent nodes a non-zero consistency gradient (exactly zero at the fixed point)."""
    c = make_doc_cosmos(aggregator="concat", seed=3)
    rng = np.random.default_rng(4)
    data_nodes = ["A", "C", "E", "G", "H", "I"]
    full = {v: rng.normal(size=(6, c.dims[v])) * 0.6 for v in data_nodes}
    latent = [v for v in c.nodes if v not in full]
    X, info = c.solve(full, latent, tol=1e-13, max_iter=5000)
    assert info["converged"]
    E0, diff, delta = c.energy_terms(X)
    u = latent[0]
    g = -diff[u] / c.dims[u]
    for v in c.out_nb[u]:
        g = g + delta[v][:, c.cols[(u, v)]] @ c.W[(u, v)].data.T
    eps = 1e-6
    for (i, j) in [(0, 0), (2, 3), (5, 1)]:
        Xp = {k: v.copy() for k, v in X.items()}
        Xm = {k: v.copy() for k, v in X.items()}
        Xp[u][i, j] += eps
        Xm[u][i, j] -= eps
        num = (c.energy_terms(Xp)[0] - c.energy_terms(Xm)[0]) / (2 * eps)
        assert abs(num - 2 * g[i, j] / len(X[u])) < 1e-7
    into = [k for k in c.W if k[1] in latent]
    _L, g0 = c.consistency(X)
    assert max(np.abs(g0["W"][k]).max() for k in into) < 1e-10
    Xr, energies = c.relax_latents(X, latent, steps=8)
    assert all(b <= a + 1e-12 for a, b in zip(energies, energies[1:])) and energies[-1] < energies[0]
    _L, g1 = c.consistency(Xr)
    assert max(np.abs(g1["W"][k]).max() for k in into) > 1e-4
