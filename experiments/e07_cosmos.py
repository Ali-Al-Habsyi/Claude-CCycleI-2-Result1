"""E07 — The DLCosmos of CROSSDL_DERIVATIVES (3 data nodes, interlink order 1, terminals).

Nodes: A, C, E = order-0 codes of D1 (vision), D2 (sound), D5 (graph);
B, D, F = latent first-order interlink nodes; G, H, I = order −1 terminal
views (PCA of the raw observations of D1, D2, D5).  All six of A–F are
mutually linked (K6), terminals are linked to their data node: 36 matrices.

1. derivative verification: adjoint implicit gradient vs forward-mode
   InnerConvergence vs finite differences; WormPropagation gradients vs the
   implicit gradient as a function of worm length (looped / loopless)
2. training with every method: implicit, worm (looped), worm (loopless),
   unrolled sweeps, StarPropagation, consistency (+ Gauss–Newton), both ⊕
   (concat, document-exact) and sum aggregation
3. inference of a held-out data node from the other two (code space and, via
   the intralink decoders, data space) vs. the direct star-system fusion
4. the linear cosmos and the closed form x_U = (I − H)^{-1} G
5. symbolic matrix algebra of the system (exported to docs/matrix_algebra)
"""
import os
import time

import numpy as np

from common import ROOT, fig_path, load_result, load_system, log, save_result

from creation.analysis import audit, summarize_audit
from creation.cosmos import CosmosTrainer, DLCosmos, sample_worm, worm_forward_backward
from creation.graph import SymbolicCosmos, cosmos_graph, doc_exact_cosmos_graph, first_order_family
from creation.viz import plots

MAP = {"A": "D1", "C": "D2", "E": "D5"}
TERM = {"A": "G", "C": "H", "E": "I"}


def pca_views(data, name, k=24):
    X = data.flat(name, "train")
    mu = X.mean(0)
    _u, _s, vt = np.linalg.svd(X[:8000] - mu, full_matrices=False)
    V = vt[:k]
    out = {s: (data.flat(name, s) - mu) @ V.T for s in ("train", "val", "test")}
    sd = out["train"].std(0) + 1e-8
    return {s: (v / sd * 0.5).astype(np.float64) for s, v in out.items()}


def build(aggregator, dims, seed=0, acts=None, init_scale=0.5):
    g = doc_exact_cosmos_graph()
    acts = acts or {v: ("tanh" if v in ("B", "D", "F") else "identity") for v in g.nodes}
    return DLCosmos(g, dims, acts, aggregator=aggregator, init_scale=init_scale, seed=seed)


def cosmos_data(bank, data):
    d = {}
    for node, name in MAP.items():
        d[node] = {s: 0.5 * bank.get(name, s)[: (data.sizes["train"] if s == "train" else None)].astype(np.float64)
                   for s in ("train", "val", "test")}
        d[TERM[node]] = pca_views(data, name)
    return d


def fd_check(cosmos, obs, U, targets, n_coords=40, eps=1e-6, seed=0):
    vec = cosmos.get_vector()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(vec), n_coords, replace=False)
    num = []
    for i in idx:
        v = vec.copy()
        v[i] += eps
        cosmos.set_vector(v)
        lp = cosmos.loss(cosmos.solve(obs, U, tol=1e-12, max_iter=5000)[0], targets)[0]
        v[i] -= 2 * eps
        cosmos.set_vector(v)
        lm = cosmos.loss(cosmos.solve(obs, U, tol=1e-12, max_iter=5000)[0], targets)[0]
        num.append((lp - lm) / (2 * eps))
    cosmos.set_vector(vec)
    return idx, np.array(num)


if __name__ == "__main__":
    world, data, links, codes, bank = load_system("star5")
    cd = cosmos_data(bank, data)
    d_code = cd["A"]["train"].shape[1]
    dims = {"A": d_code, "C": d_code, "E": d_code, "B": 30, "D": 30, "F": 30, "G": 24, "H": 24, "I": 24}
    results = {}

    # ---------------------------------------------------------------- 1. derivatives
    log("derivative verification")
    c = build("concat", dims, seed=1)
    trainer = CosmosTrainer(c, cd, ["A", "C", "E"], ["B", "D", "F"], TERM, seed=1)
    obs, U, targets = trainer.make_task(np.arange(64), ["A", "C"], "train")
    L, grads, X, info = c.implicit_gradient(obs, U, targets, tol=1e-12, max_iter=5000, adjoint_tol=1e-13)
    gvec = c.grads_to_vector(grads)
    idx, num = fd_check(c, obs, U, targets)
    rng = np.random.default_rng(3)
    dW = {k: rng.normal(size=p.data.shape) for k, p in c.W.items()}
    db = {v: rng.normal(size=p.data.shape) for v, p in c.b.items()}
    dd, jinfo = c.directional_derivative(obs, U, targets, dW, db, tol=1e-12)
    dot = float(sum(np.sum(grads["W"].get(k, 0.0) * dW[k]) for k in dW) + sum(np.sum(grads["b"].get(v, 0.0) * db[v]) for v in db))
    worm_rows = []
    for loops in (True, False):
        for length in (2, 4, 8, 16, 32, 64, 128, 256):
            cos, rel = [], []
            for s in range(6):
                worm = sample_worm(c, length, np.random.default_rng(100 + s), loops=loops)
                worm = worm + [t for t in targets]
                _L, gw, _X, nup = worm_forward_backward(c, obs, U, targets, worm)
                wv = c.grads_to_vector(gw)
                cos.append(float(wv @ gvec / (np.linalg.norm(wv) * np.linalg.norm(gvec) + 1e-30)))
                rel.append(float(np.linalg.norm(wv - gvec) / np.linalg.norm(gvec)))
            worm_rows.append({"loops": loops, "length": length, "cosine": float(np.mean(cos)), "rel_error": float(np.mean(rel)),
                              "updates": nup})
    results["derivatives"] = {
        "fd_max_abs_error": float(np.max(np.abs(gvec[idx] - num))), "fd_max_abs_grad": float(np.max(np.abs(num))),
        "jvp_vs_adjoint_abs_error": abs(dd - dot), "jvp_value": dd, "adjoint_value": dot,
        "forward_iterations": info["iterations"], "adjoint_iterations": info["adjoint_iterations"],
        "inner_convergence_iterations": jinfo["iterations"], "spectral_radius": c.spectral_radius(X, U)["max"],
        "worm": worm_rows,
    }
    log(f"FD error {results['derivatives']['fd_max_abs_error']:.2e}, JVP vs adjoint {abs(dd - dot):.2e}")

    # consistency gradients of the links INTO the latent interlink nodes: exactly zero at the latent fixed point,
    # non-zero after energy relaxation of the latent states (the reason StarPropagation / consistency relax latents)
    obs_all, U_all, tg_all = trainer.make_task(np.arange(256), ["A", "C", "E"], "train")
    full = {**obs_all, **tg_all}
    lat = [v for v in c.nodes if v not in full]
    Xfp, _ = c.solve(full, lat, tol=1e-12, max_iter=5000)
    into = [k for k in c.W if k[1] in lat]
    relax_rows = []
    for steps in (0, 1, 3, 10, 30):
        Xr, energies = c.relax_latents(Xfp, lat, steps=steps) if steps else (Xfp, [c.energy_terms(Xfp)[0]])
        _Lc, gc = c.consistency(Xr)
        relax_rows.append({"relax_steps": steps, "energy": energies[-1],
                           "grad_norm_into_latent": float(np.sqrt(sum(np.sum(gc["W"][k] ** 2) for k in into))),
                           "grad_norm_into_data": float(np.sqrt(sum(np.sum(gc["W"][k] ** 2) for k in c.W if k not in into)))})
    results["latent_relaxation"] = relax_rows
    log(f"latent relaxation: {relax_rows}")

    # ---------------------------------------------------------------- 2. training methods
    methods = [("implicit", {}), ("worm", {"n_worms": 4, "length": 24, "loops": True}),
               ("worm_loopless", {"n_worms": 6, "length": 9, "loops": False}), ("unrolled", {"sweeps": 8}),
               ("starprop", {"sweeps": 30}), ("consistency", {})]
    curves, final = {}, {}
    audits = []
    steps = 1500
    for agg in ("concat", "sum"):
        for name, cfg in methods:
            if agg == "sum" and name not in ("implicit", "worm", "consistency"):
                continue
            cm = build(agg, dims, seed=7)
            init = {k: p.data.copy() for k, p in cm.named_parameters()}
            tr = CosmosTrainer(cm, cd, ["A", "C", "E"], ["B", "D", "F"], TERM, lr=3e-3, seed=7)
            m = "worm" if name == "worm_loopless" else name
            t0 = time.time()
            hist = tr.train(m, steps, batch=256, eval_every=150, cfg=cfg)
            secs = time.time() - t0
            ev = tr.evaluate("test", max_samples=2000)
            dec = {}
            for node, nm in MAP.items():
                obs_set = [n for n in ("A", "C", "E") if n != node]
                obs, U, _t = tr.make_task(np.arange(2000), obs_set, "test")
                Xs, _info = tr.infer(obs, U)
                pred_code = Xs[node] / 0.5
                dec[nm] = data.nmse(nm, links[nm].decode_array(bank.raw(nm, pred_code.astype(np.float32))), "test")
            key = f"{agg}/{name}"
            curves[key] = hist
            final[key] = {"code_nmse_loo": ev["per_set"],
                          "mean_code_nmse": ev["mean_nmse"], "data_nmse": dec, "seconds": secs,
                          "fallbacks": tr.fallbacks, "solver_iterations": ev["solver_iterations"],
                          "converged_fraction": ev["converged_fraction"], "final_spectral_radius": hist["spectral_radius"][-1],
                          "params": cm.num_parameters()}
            audits += audit(init, {k: p.data for k, p in cm.named_parameters()}, model=f"cosmos:{key}")
            log(f"{key:22s} mean code NMSE {ev['mean_nmse']:.4f} data {dec} ({secs:.0f}s, fallbacks {tr.fallbacks})")

    # Gauss–Newton (Newton–Raphson on isolated matrices) on the consistency objective
    cg = build("concat", dims, seed=7)
    init_gn = {k: p.data.copy() for k, p in cg.named_parameters()}
    trg = CosmosTrainer(cg, cd, ["A", "C", "E"], ["B", "D", "F"], TERM, seed=7)
    gn_curve, gn_loo, gn_conv = [], [trg.evaluate("val", max_samples=1000)["mean_nmse"]], []
    for it in range(6):
        obs, U, targets = trg.make_task(np.random.default_rng(it).choice(20000, 1024, replace=False), ["A", "C", "E"], "train")
        full = {**obs, **targets}
        Xf, _ = cg.solve(full, ["B", "D", "F"], tol=1e-6, max_iter=300)
        Xf, _ = cg.relax_latents(Xf, ["B", "D", "F"], steps=10)
        for v in ("A", "C", "E", "G", "H", "I", "B", "D", "F"):   # every isolated matrix, latent nodes included
            cg.gauss_newton_node(Xf, v, iters=1, damping=1e-3)
        Xf, _ = cg.solve(full, ["B", "D", "F"], tol=1e-6, max_iter=300)
        gn_curve.append(cg.consistency(Xf, grads=False)[0])
        ev_it = trg.evaluate("val", max_samples=1000)
        gn_loo.append(ev_it["mean_nmse"])
        gn_conv.append(ev_it["converged_fraction"])
    ev_gn = trg.evaluate("test", max_samples=2000)
    final["concat/gauss_newton"] = {"mean_code_nmse": ev_gn["mean_nmse"], "consistency_curve": gn_curve,
                                    "val_loo_curve": gn_loo, "converged_fraction_curve": gn_conv,
                                    "converged_fraction": ev_gn["converged_fraction"]}
    audits += audit(init_gn, {k: p.data for k, p in cg.named_parameters()}, model="cosmos:concat/gauss_newton")
    log(f"Gauss-Newton: consistency {gn_curve[0]:.4f} -> {gn_curve[-1]:.4f}, val LOO {gn_loo[0]:.4f} -> {gn_loo[-1]:.4f}, "
        f"converged fraction {gn_conv}")

    # direct star-system baselines from E04
    e04 = {r["key"]: r for r in load_result("e04_combinatorics")["table"]}
    baseline = {"D1": e04["D1<-D2+D5"]["data_nmse_test"], "D2": e04["D2<-D1+D5"]["data_nmse_test"],
                "D5": e04["D5<-D1+D2"]["data_nmse_test"]}

    # ---------------------------------------------------------------- 4. linear cosmos
    lin = build("sum", dims, seed=3, acts={v: "identity" for v in doc_exact_cosmos_graph().nodes}, init_scale=0.2)
    trl = CosmosTrainer(lin, cd, ["A", "C", "E"], ["B", "D", "F"], TERM, lr=2e-3, seed=3, kappa=0.95)
    hist_lin = trl.train("implicit", 800, batch=256, eval_every=200)
    obs, U, _t = trl.make_task(np.arange(500), ["A", "C"], "test")
    Xit, _ = lin.solve(obs, U, tol=1e-13, max_iter=20000)
    closed = lin.closed_form_linear(obs, U)
    results["linear"] = {"closed_form_max_abs_diff": float(max(np.max(np.abs(Xit[v] - closed[v])) for v in U)),
                         "mean_code_nmse": trl.evaluate("test")["mean_nmse"], "history": hist_lin["val_nmse"]}

    # ---------------------------------------------------------------- 5. symbolic algebra
    out_dir = os.path.join(ROOT, "docs", "matrix_algebra")
    sym = SymbolicCosmos(doc_exact_cosmos_graph())
    sym_counts = {"doc_exact": sym.export_markdown(os.path.join(out_dir, "dlcosmos_3node_order1_terminals.md"),
                                                    "DLCosmos — 3 data nodes, interlink order 1, terminals G, H, I", target="E")}
    for n in (3, 4, 5, 6, 7):
        g = cosmos_graph(n, 1, "complete", "complete")
        sym_counts[f"first_order_n{n}"] = SymbolicCosmos(g).export_markdown(
            os.path.join(out_dir, f"first_order_interlinks_n{n}.md"), f"First-order interlinks, {n} data nodes",
            max_sensitivity=None if n == 3 else 60)
    g2 = cosmos_graph(3, 2, "complete", "complete")
    sym_counts["second_order_n3"] = SymbolicCosmos(g2).export_markdown(
        os.path.join(out_dir, "second_order_interlinks_n3.md"), "Second-order interlinks, 3 data nodes")
    results["symbolic"] = {"counts": sym_counts, "family": first_order_family()}

    # ---------------------------------------------------------------- figures
    fig, axes = plots.plt.subplots(1, 3, figsize=(16, 4.3))
    for key, h in curves.items():
        axes[0].plot(h["step"], h["val_nmse"], marker="o", ms=2, label=key)
        axes[1].plot(h["time"], h["val_nmse"], ms=2, label=key)
        axes[2].plot(h["step"], h["spectral_radius"], label=key)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("training step")
    axes[0].set_ylabel("val leave-one-out NMSE (code space)")
    axes[0].set_title("E07 · DLCosmos training methods")
    axes[0].legend(fontsize=6.5)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("wall-clock seconds")
    axes[1].set_title("…vs time")
    axes[2].set_xlabel("training step")
    axes[2].set_ylabel("spectral radius ρ(∂F_U/∂x_U)")
    axes[2].axhline(1.0, color="black", ls="--", lw=1)
    axes[2].set_title("Convergence certificate of the fixed point")
    plots.save(fig, fig_path("e07_training"))

    fig, axes = plots.plt.subplots(1, 2, figsize=(12, 4))
    for loops, col in ((True, plots.PALETTE[0]), (False, plots.PALETTE[1])):
        rr = [r for r in worm_rows if r["loops"] == loops]
        axes[0].plot([r["length"] for r in rr], [r["cosine"] for r in rr], marker="o", color=col,
                     label="looped worm" if loops else "loopless worm")
        axes[1].plot([r["length"] for r in rr], [r["rel_error"] for r in rr], marker="o", color=col,
                     label="looped worm" if loops else "loopless worm")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("worm length")
        ax.legend()
    axes[0].set_ylabel("cosine(worm gradient, implicit gradient)")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("relative error to implicit gradient")
    axes[0].set_title("E07 · WormPropagation → exact gradient as the worm grows")
    plots.save(fig, fig_path("e07_worm_gradients"))

    keys = [k for k in final if "data_nmse" in final[k]]
    fig, ax = plots.plt.subplots(figsize=(12, 4))
    xs = np.arange(len(keys))
    for j, nm in enumerate(("D1", "D2", "D5")):
        ax.bar(xs + (j - 1) * 0.26, [final[k]["data_nmse"][nm] for k in keys], width=0.26, label=f"{nm} ← other two",
               color=plots.PALETTE[j])
        ax.axhline(baseline[nm], color=plots.PALETTE[j], ls="--", lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(keys, rotation=30, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("test data NMSE (dashed: direct fusion E04)")
    ax.set_title("E07 · Leave-one-out inference through the DLCosmos fixed point, decoded to data space")
    ax.legend()
    plots.save(fig, fig_path("e07_inference"))

    save_result("e07_cosmos", {"results": results, "final": final, "baseline_direct_fusion": baseline,
                               "curves": {k: {kk: v[kk] for kk in ("step", "val_nmse", "spectral_radius", "time")}
                                          for k, v in curves.items()},
                               "dims": dims, "audit_summary": summarize_audit(audits), "audit": audits})
    log("done")
