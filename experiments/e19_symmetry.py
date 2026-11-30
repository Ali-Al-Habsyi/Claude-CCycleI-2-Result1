"""E19 — Star symmetry of the derivatives ("Star-Group-Invariant backpropagation
if not absence of invariance").

The symmetric group S_n acts on a CBG cosmos with identical node dimensions by
relabelling nodes: θ ↦ πθ moves every link matrix M_uv to M_π(u)π(v).  The
gradient map θ ↦ ∇L(θ) is S_n-equivariant exactly when the loss is invariant,
L(πθ) = L(θ).  Which relabellings leave the loss invariant — the symmetry group
of the learning problem — depends on the objective and on the data:

* symmetric data (every node carries the same sample) and a symmetric
  objective (consistency over all nodes): all of S_n;
* symmetric data, designated target (infer D1 from the others): only the
  stabiliser S_{n−1} of the target;
* the real star data (codes of D1…D5): only the identity.

The experiment counts the invariant relabellings of a 5-node cosmos for each
case (all 120 elements of S_5), verifies gradient equivariance where the loss
is invariant, and measures the learned asymmetry of the E03 star system.
"""
import itertools

import numpy as np

from common import fig_path, load_result, load_system, log, save_result

from creation.cosmos import DLCosmos
from creation.graph import complete_bidirectional_graph
from creation.viz import plots

D = 8
TARGET = "D1"


def permuted_copy(c, perm, names):
    """Relabel nodes: the matrix of link (u, v) moves to link (π(u), π(v))."""
    mapping = {names[i]: names[perm[i]] for i in range(len(names))}
    d = DLCosmos(c.graph, c.dims, c.act, aggregator=c.aggregator, seed=0)
    for (u, v), p in c.W.items():
        d.W[(mapping[u], mapping[v])].data = p.data.copy()
    for v, p in c.b.items():
        d.b[mapping[v]].data = p.data.copy()
    return d, mapping


def target_loss(c, X, Y):
    obs = {v: X[v] for v in X if v != TARGET}
    L, g, _X, info = c.implicit_gradient(obs, [TARGET], {TARGET: Y}, tol=1e-13, max_iter=20000)
    return L, g


if __name__ == "__main__":
    n = 5
    names = [f"D{i + 1}" for i in range(n)]
    g = complete_bidirectional_graph(n, names)
    c = DLCosmos(g, {v: D for v in names}, {v: "tanh" for v in names}, aggregator="sum", init_scale=0.8, seed=1)
    rng = np.random.default_rng(0)
    Z = np.tanh(rng.normal(size=(256, D)))
    sym = {v: Z for v in names}                                       # exchangeable (identical) node data
    _w, _d, _l, _c, bank = load_system("star5")
    real = {v: 0.5 * bank.get(v, "val")[:256, :D].astype(np.float64) for v in names}
    Y_sym = 0.5 * np.tanh(rng.normal(size=(256, D)))
    Y_real = real[TARGET]

    base = {"sym_cons": c.consistency(sym), "real_cons": c.consistency(real),
            "sym_target": target_loss(c, sym, Y_sym), "real_target": target_loss(c, real, Y_real)}
    rows = {k: [] for k in base}
    equivariance = []
    for perm in itertools.permutations(range(n)):
        d, mp = permuted_copy(c, perm, names)
        fixes_target = mp[TARGET] == TARGET
        for key in base:
            L0 = base[key][0]
            if key.endswith("cons"):
                Lp, gp = d.consistency(sym if key.startswith("sym") else real)
            else:
                Lp, gp = target_loss(d, sym if key.startswith("sym") else real, Y_sym if key.startswith("sym") else Y_real)
            rel = abs(Lp - L0) / abs(L0)
            rows[key].append({"perm": list(perm), "fixes_target": bool(fixes_target), "rel_change": float(rel)})
            if key == "sym_cons":
                g0 = base[key][1]
                equivariance.append(max(float(np.max(np.abs(gp["W"][(mp[u], mp[v])] - g0["W"][(u, v)]))) for (u, v) in c.W))
            if key == "sym_target" and fixes_target:
                g0 = base[key][1]
                equivariance.append(max(float(np.max(np.abs(gp["W"].get((mp[u], mp[v]), 0) - g0["W"].get((u, v), 0))))
                                        for (u, v) in c.W))
    TOL = 1e-12
    summary = {}
    for key, rr in rows.items():
        inv = [r for r in rr if r["rel_change"] < TOL]
        non = [r["rel_change"] for r in rr if r["rel_change"] >= TOL]
        summary[key] = {"invariant": len(inv), "invariant_fix_target": int(sum(r["fixes_target"] for r in inv)),
                        "mean_rel_change_others": float(np.mean(non)) if non else 0.0,
                        "max_rel_change": float(max(r["rel_change"] for r in rr))}
        log(f"{key}: {len(inv)} of {len(rr)} relabellings leave the loss invariant; mean rel. change of the others "
            f"{summary[key]['mean_rel_change_others']:.3e}")
    e03 = load_result("e03_interlinks")
    best = e03["best_family"]
    M = np.array(e03["matrices"][best]["data_nmse"], dtype=float)
    mask = ~np.isnan(M)
    sym_part = 0.5 * (M + M.T)
    asym_index = float(np.linalg.norm((M - sym_part)[mask]) / np.linalg.norm(M[mask]))
    out = {"permutations": 120, "summary": summary, "gradient_equivariance_max_error": float(np.max(equivariance)),
           "equivariance_checks": len(equivariance), "learned_predictability_asymmetry_index": asym_index,
           "labels": {"sym_cons": "identical node data, consistency over all nodes",
                      "sym_target": "identical node data, infer D1 from the others",
                      "real_cons": "star data (codes of D1…D5), consistency over all nodes",
                      "real_target": "star data, infer D1 from the others"}}

    fig, axes = plots.plt.subplots(1, 2, figsize=(13, 4.2))
    for k, key in enumerate(("sym_cons", "sym_target", "real_cons", "real_target")):
        vals = np.log10(np.array([r["rel_change"] for r in rows[key]]) + 1e-17)
        axes[0].hist(vals, bins=30, alpha=0.75, color=plots.PALETTE[k],
                     label=f"{out['labels'][key]} ({summary[key]['invariant']} invariant)")
    axes[0].axvline(np.log10(TOL), color="k", ls=":", lw=0.8)
    axes[0].set_xlabel("log10 |L(πθ) − L(θ)| / L(θ) over the 120 relabellings π ∈ S_5")
    axes[0].set_ylabel("relabellings")
    axes[0].set_title("E19 · Symmetry group of the learning problem")
    axes[0].legend(fontsize=6.5)
    names_m = e03["names"]
    plots.heatmap(axes[1], M - M.T, names_m, names_m, f"Learned asymmetry NMSE(i→j) − NMSE(j→i) (index {asym_index:.2f})",
                  fmt="{:+.2f}", cmap="RdBu", vmin=-1, vmax=1)
    plots.save(fig, fig_path("e19_symmetry"))
    save_result("e19_symmetry", out)
    log("done")
