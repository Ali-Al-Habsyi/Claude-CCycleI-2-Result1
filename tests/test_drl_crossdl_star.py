"""DRL agents, Cross-DL systems, star-system components and the obs-CNN lens."""
import numpy as np

from creation.crossdl import (CrossDLRing, CyclicSEM, adjusted_rand_index, fiml_estimate, linear_system, ols_estimate,
                              run_triangle, sample_linear)
from creation.crossdl.functional_regression import DOC_PARENTS
from creation.drl import (PPO, HypersimplexEnv, MonteCarloES, QLearning, SarsaLambda, StarTraversalEnv, exact_optimum,
                          greedy_policy, project_simplex, stacking_oracle)
from creation.lens import ObsCNN
from creation.star import CodeBank, InterlinkHierarchyModel, cka_matrix, holonomy, interbrain_maps
from creation.star.interlink import LINK_FAMILIES, LinkNet
from creation.graph import interlink_hierarchy
from creation.autodiff import Tensor


def synergy_loss(S):
    S = set(S)
    if {0, 1} <= S:
        return 0.05
    return {frozenset(): 1.0}.get(frozenset(S), 0.9 if 0 in S or 1 in S else (0.8 if 2 in S else 1.0))


def test_tabular_agents_reach_optimum_where_greedy_fails():
    mk = lambda i: StarTraversalEnv(synergy_loss, 4, [1.0, 1.0, 0.5, 2.0], cost_weight=0.12)  # noqa: E731
    opt = exact_optimum(mk(0))
    assert greedy_policy(mk(0))["return"] < opt["value"] - 0.1
    for cls in (QLearning, SarsaLambda, MonteCarloES):
        ag = cls(mk(0), seed=0)
        ag.train(800)
        assert abs(ag.greedy_return()["return"] - opt["value"]) < 1e-9


def test_ppo_learns_toy_navigation():
    mk = lambda i: StarTraversalEnv(synergy_loss, 4, [1.0, 1.0, 0.5, 2.0], cost_weight=0.12)  # noqa: E731
    env = mk(0)
    ppo = PPO(env.obs_dim, env.n_actions, seed=0)
    ppo.train(mk, 30, n_envs=8, steps_per_env=24)
    assert ppo.greedy_rollout(mk(0))["return"] > exact_optimum(env)["value"] - 0.05


def test_ppo_keep_best_restores_best_checkpoint():
    """With keep_best the returned policy is the checkpoint with the best evaluation score."""
    mk = lambda i: StarTraversalEnv(synergy_loss, 4, [1.0, 1.0, 0.5, 2.0], cost_weight=0.12)  # noqa: E731
    env = mk(0)
    ppo = PPO(env.obs_dim, env.n_actions, seed=2)
    score = lambda a: a.greedy_rollout(mk(0))["return"]  # noqa: E731
    hist = ppo.train(mk, 12, n_envs=4, steps_per_env=16, eval_fn=score, eval_every=2, keep_best=True)
    assert hist["best_eval"] == max(hist["eval"])
    assert abs(score(ppo) - hist["best_eval"]) < 1e-12
    hist2 = ppo.train(mk, 6, n_envs=4, steps_per_env=16, eval_fn=lambda a: -score(a), eval_every=2, keep_best=True,
                      maximize=False)
    assert hist2["best_eval"] == min(hist2["eval"])


def test_simplex_projection_and_stacking():
    w = project_simplex(np.array([0.3, 2.0, -1.0]))
    assert abs(w.sum() - 1) < 1e-12 and (w >= 0).all()
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(200, 4))
    P = np.stack([Y + rng.normal(size=Y.shape) * s for s in (0.1, 0.5, 1.0)])
    res = stacking_oracle(P, Y)
    assert res["weights"][0] > 0.6
    env = HypersimplexEnv(P, Y, step=0.2)
    obs, mask = env.reset()
    _o, r, _d, info = env.step(0)
    assert r > 0 and abs(info["weights"].sum() - 1) < 1e-9


def test_link_families_shapes():
    for fam in LINK_FAMILIES:
        net = LinkNet(fam, 32, 16, hidden=32, rng=np.random.default_rng(0))
        assert net(Tensor(np.zeros((3, 32), dtype=np.float32))).shape == (3, 16)


def _toy_codes(n=600, d=6, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 3))
    out = {}
    for k, name in enumerate(["A", "B", "C"]):
        M = rng.normal(size=(3, d))
        h = np.tanh(z @ M) + 0.01 * rng.normal(size=(n, d))
        out[name] = {"train": h[:400].astype(np.float32), "val": h[400:500].astype(np.float32),
                     "test": h[500:].astype(np.float32)}
    return out


def test_ring_and_triangle_train():
    codes = _toy_codes()
    ring = CrossDLRing(["A", "B", "C"], codes, hidden=32, seed=0)
    hist = ring.train("circular", steps=60, batch=64, eval_every=20)
    assert hist["mean_link_nmse"][-1] < hist["mean_link_nmse"][0]
    tri = run_triangle(codes, ("A", "B", "C"), steps=60, batch=64, hidden=32)
    assert set(tri["means"]) >= {"joint", "cycle", "pool", "circular"}


def test_hierarchy_and_brains():
    codes = _toy_codes()
    levels = interlink_hierarchy(["A", "B", "C"], 2, "ring")
    from creation.optim import TrainConfig
    H = InterlinkHierarchyModel(levels, d_code=4, hidden=16)
    stats = H.fit(codes, TrainConfig(steps=50, batch_size=64, eval_every=50))
    assert len(stats) == 6 and H.count(2) == 9
    assert H.features("test", 2).shape == (100, 3 * 6 + 6 * 4)
    tr = [codes[k]["train"] for k in "ABC"]
    te = [codes[k]["test"] for k in "ABC"]
    assert np.allclose(np.diag(cka_matrix(te)), 1.0)
    R2, maps = interbrain_maps(tr, te)
    assert holonomy(te, maps)["triples"] == 6


def test_functional_regression_and_bias():
    sem = CyclicSEM(DOC_PARENTS, dim=3, seed=0)
    X, eps, sweeps = sem.sample(500, np.random.default_rng(0))
    assert sweeps < 300
    A = linear_system(DOC_PARENTS, seed=1)
    Xl = sample_linear(A, 20000, np.random.default_rng(1))
    bias_ols = np.abs(ols_estimate(Xl, A != 0) - A).max()
    est, _ = fiml_estimate(Xl, A != 0, steps=600)
    assert np.abs(est - A).max() < bias_ols
    assert adjusted_rand_index([0, 0, 1, 1], [1, 1, 0, 0]) == 1.0


def test_obscnn_levels():
    lens = ObsCNN.gabor(3, 5)
    img = np.random.default_rng(0).normal(size=(16, 16)).astype(np.float32)
    levels = lens.decompose(img, 3)
    assert [len(l) for l in levels] == [3, 9, 27]
    assert lens.state(img, 2).shape[0] == 3 + 36


def test_codebank_roundtrip():
    codes = _toy_codes()
    bank = CodeBank(codes)
    raw = bank.raw("A", bank.get("A", "test"))
    assert np.allclose(raw, codes["A"]["test"], atol=1e-5)
