"""E11 — DLFunctionalRegressionLoopBootstrapStarSystem and the ▽-algebra.

* the cyclic system X1 = f1(X5, X4) … X6 = f6(X4, X5) sampled at equilibrium
* the StarSystemGraph (adjacency Â) learned by gated regressors (group lasso)
* loop-bootstrap generation of artificial data ("loop 1 → 2 → … → 6 → 1")
  and loop imputation of unobserved variables
* linear analysis: OLS simultaneity bias in the cyclic system vs. the DAG
  restriction j > i (the documents' (***)), full-information ML (log|det|)
* ▽: associativity, commutativity up to permutation, identity, no inverses;
  solution homomorphism solve(A1 ▽ A2) = solve(A1) ⊕ solve(A2)
"""
import numpy as np

from common import fig_path, log, save_result

from creation.analysis import bootstrap_ci
from creation.crossdl import (DOC_PARENTS, CyclicSEM, fiml_estimate, fit_regressors, gibbs_dependency_network,
                              learn_structure, linear_system, loop_bootstrap, ols_estimate, predict_reg, rbf_mmd,
                              sample_linear, structure_metrics)
from creation.crossdl.functional_regression import loop_gain
from creation.graph import nabla, nabla_homomorphism_error, nabla_properties
from creation.viz import plots

if __name__ == "__main__":
    out = {}
    sem = CyclicSEM(DOC_PARENTS, dim=6, gain=0.9, noise=0.25, seed=0)
    rng = np.random.default_rng(0)
    Xtr, eps_tr, sweeps = sem.sample(20000, rng)
    Xva, _, _ = sem.sample(2000, rng)
    Xte, _, _ = sem.sample(4000, rng)
    vars_ = sem.vars
    log(f"equilibrium reached after {sweeps} Gauss–Seidel sweeps")

    G, regs, val_nmse = learn_structure(Xtr, Xva, vars_, lam=3e-3, steps=2500)
    A = sem.adjacency()
    metrics = structure_metrics(G, A)
    log(f"structure: {metrics}")
    out["structure"] = {"gates": G, "true": A, "metrics": metrics, "val_nmse": val_nmse, "sweeps": sweeps}

    # ---------------------------------------------------------- loop bootstrap
    learned_parents = {j: [vars_[i] for i in range(len(vars_)) if G[i, vars_.index(j)] > metrics["threshold"]] or
                       [vars_[int(np.argmax(G[:, vars_.index(j)]))]] for j in vars_}
    true_parents = {j: [i for i in DOC_PARENTS[j] if i != j] for j in vars_}
    regs_learned, val_learned = fit_regressors(Xtr, Xva, learned_parents)
    regs_true, val_true = fit_regressors(Xtr, Xva, true_parents)
    real = np.concatenate([Xte[j] for j in vars_], 1)
    cov_err = lambda Y: float(np.linalg.norm(np.cov(Y.T) - np.cov(real.T)) / np.linalg.norm(np.cov(real.T)))  # noqa: E731
    samples = {}
    for label, regs_used in (("structural loop (learned graph)", regs_learned), ("structural loop (true graph)", regs_true)):
        resid_s = {j: (Xtr[j] - predict_reg(regs_used[j], Xtr)).astype(np.float32) for j in vars_}
        zeros = {j: np.zeros((4000, sem.dim), dtype=np.float32) for j in vars_}
        syn, info = loop_bootstrap(regs_used, resid_s, vars_, 4000, np.random.default_rng(1), sweeps=300, init=zeros)
        samples[label] = np.concatenate([syn[j] for j in vars_], 1)
    gain_true = loop_gain(lambda X: {j: sem.f(X, j) for j in vars_}, Xte, vars_)
    gain_fitted = loop_gain(lambda X: {j: predict_reg(regs_true[j], X).astype(np.float64) for j in vars_}, Xte, vars_)
    gain_learned = loop_gain(lambda X: {j: predict_reg(regs_learned[j], X).astype(np.float64) for j in vars_}, Xte, vars_)
    # the documents' restriction (***): X_j depends only on X_i with i < j (a DAG) — the loop is then exact
    dag_parents = {j: [i for i in DOC_PARENTS[j] if i < j] for j in vars_}
    sem_dag = CyclicSEM(dag_parents, dim=6, gain=0.9, noise=0.25, seed=0)
    Dtr, _e, _s = sem_dag.sample(20000, np.random.default_rng(10))
    Dva, _e, _s = sem_dag.sample(2000, np.random.default_rng(11))
    Dte, _e, _s = sem_dag.sample(4000, np.random.default_rng(12))
    regs_dag, _v = fit_regressors(Dtr, Dva, dag_parents)
    resid_dag = {j: (Dtr[j] - predict_reg(regs_dag[j], Dtr)).astype(np.float32) for j in vars_}
    syn_dag, _ = loop_bootstrap(regs_dag, resid_dag, vars_, 4000, np.random.default_rng(1), sweeps=300,
                                init={j: np.zeros((4000, sem.dim), dtype=np.float32) for j in vars_})
    real_dag = np.concatenate([Dte[j] for j in vars_], 1)
    out["loop_gain"] = {"true_cyclic_system": gain_true, "fitted_structural_loop": gain_fitted,
                        "fitted_structural_loop_learned_graph": gain_learned,
                        "dag_structural_loop_mmd": rbf_mmd(real_dag, np.concatenate([syn_dag[j] for j in vars_], 1)),
                        "dag_real_vs_real_mmd": rbf_mmd(real_dag[:2000], real_dag[2000:])}
    log(f"loop gain true {gain_true}, fitted {gain_fitted}; DAG loop MMD {out['loop_gain']['dag_structural_loop_mmd']:.4f}")
    resid_full = {j: (Xtr[j] - predict_reg(regs[j], Xtr)).astype(np.float32) for j in vars_}
    syn_naive, _ = loop_bootstrap(regs, resid_full, vars_, 4000, np.random.default_rng(1), sweeps=200,
                                  init={j: np.zeros((4000, sem.dim), dtype=np.float32) for j in vars_})
    samples["naive loop (full conditionals, fixed noise)"] = np.concatenate([syn_naive[j] for j in vars_], 1)
    syn_gibbs = gibbs_dependency_network(regs, resid_full, vars_, 4000, np.random.default_rng(4), Xtr, sweeps=30)
    samples["dependency-network Gibbs"] = np.concatenate([syn_gibbs[j] for j in vars_], 1)
    samples["independent marginals"] = np.concatenate([Xtr[j][np.random.default_rng(j).permutation(20000)[:4000]] for j in vars_], 1)
    samples["diagonal Gaussian"] = np.random.default_rng(2).multivariate_normal(real.mean(0), np.diag(real.var(0)), size=4000)
    out["bootstrap"] = {"learned_parents": learned_parents, "val_nmse_learned": val_learned, "val_nmse_true": val_true,
                        "mmd": {k: rbf_mmd(real, v) for k, v in samples.items()},
                        "cov_rel_error": {k: cov_err(v) for k, v in samples.items()}}
    out["bootstrap"]["mmd"]["real vs real (reference)"] = rbf_mmd(real[:2000], real[2000:])
    out["bootstrap"]["diverged"] = {k: bool(not np.all(np.isfinite(v))) for k, v in samples.items()}
    out["bootstrap"]["mmd"] = {k: (v if np.isfinite(v) else None) for k, v in out["bootstrap"]["mmd"].items()}
    log(f"bootstrap MMD: {out['bootstrap']['mmd']}")
    resid = {j: (Xtr[j] - predict_reg(regs_learned[j], Xtr)).astype(np.float32) for j in vars_}

    imp = {}
    for hidden in ([1], [3], [5], [1, 3], [2, 4, 6]):
        clamp = {j: Xte[j] for j in vars_ if j not in hidden}
        Xi, _ = loop_bootstrap(regs_learned, resid, vars_, len(Xte[1]), np.random.default_rng(3), sweeps=200, clamp=clamp)
        imp["+".join(map(str, hidden))] = {str(j): float(np.sum((Xi[j] - Xte[j]) ** 2) / np.sum((Xte[j] - Xte[j].mean(0)) ** 2))
                                           for j in hidden}
    out["imputation"] = imp

    # ------------------------------------------------------------- linear bias
    bias_rows = []
    for dag in (False, True):
        A_true = linear_system(DOC_PARENTS, seed=1, dag=dag)
        support = A_true != 0
        for n in (200, 1000, 5000, 20000):
            errs_ols, errs_fiml = [], []
            for rep in range(8 if n <= 5000 else 4):
                Xl = sample_linear(A_true, n, np.random.default_rng(100 * rep + n))
                errs_ols.append(float(np.abs(ols_estimate(Xl, support) - A_true)[support].mean()))
                if n in (1000, 20000):
                    est, _h = fiml_estimate(Xl, support, steps=1200, lr=0.02)
                    errs_fiml.append(float(np.abs(est - A_true)[support].mean()))
            bias_rows.append({"system": "DAG (j > i)" if dag else "cyclic (document graph)", "n": n,
                              "ols_mean_abs_error": bootstrap_ci(errs_ols), "fiml_mean_abs_error":
                              bootstrap_ci(errs_fiml) if errs_fiml else None})
            log(f"{'DAG' if dag else 'cyclic'} n={n}: OLS error {np.mean(errs_ols):.4f}"
                + (f", FIML {np.mean(errs_fiml):.4f}" if errs_fiml else ""))
    out["linear_bias"] = bias_rows

    # ----------------------------------------------------------------- ▽
    rng2 = np.random.default_rng(5)
    props = nabla_properties(rng2)
    homo = []
    for _ in range(20):
        k1, k2 = rng2.integers(2, 6, size=2)
        A1 = rng2.normal(size=(k1, k1)) * 0.3
        A2 = rng2.normal(size=(k2, k2)) * 0.3
        homo.append(nabla_homomorphism_error(A1, rng2.normal(size=k1), A2, rng2.normal(size=k2)))
    # coupling two systems (interlinking instead of ▽) breaks the decomposition
    k1, k2 = 4, 5
    A1, A2 = rng2.normal(size=(k1, k1)) * 0.25, rng2.normal(size=(k2, k2)) * 0.25
    e = rng2.normal(size=k1 + k2)
    coupled = []
    for c in (0.0, 0.05, 0.1, 0.2, 0.4):
        M = nabla(A1, A2)
        M[:k1, k1:] = c * rng2.normal(size=(k1, k2))
        M[k1:, :k1] = c * rng2.normal(size=(k2, k1))
        sep = np.concatenate([np.linalg.solve(np.eye(k1) - A1, e[:k1]), np.linalg.solve(np.eye(k2) - A2, e[k1:])])
        joint = np.linalg.solve(np.eye(k1 + k2) - M, e)
        coupled.append({"coupling": c, "deviation_from_nabla_solution": float(np.max(np.abs(joint - sep)))})
    out["nabla"] = {"properties": props, "homomorphism_max_error": float(np.max(homo)), "coupling": coupled}

    # ------------------------------------------------------------- figures
    fig, axes = plots.plt.subplots(1, 3, figsize=(16, 4.4))
    lab = [f"X{j}" for j in vars_]
    plots.heatmap(axes[0], A, lab, lab, "True StarSystemGraph A (row → column)", fmt="{:.0f}", cmap="Blues", colorbar=False)
    plots.heatmap(axes[1], G, lab, lab, f"Learned gates |g| (AUROC {metrics['auroc']:.2f}, F1 {metrics['f1']:.2f})",
                  fmt="{:.2f}", cmap="Blues")
    for dag, col in ((False, plots.PALETTE[1]), (True, plots.PALETTE[2])):
        rr = [r for r in bias_rows if (r["system"].startswith("DAG")) == dag]
        axes[2].errorbar([r["n"] for r in rr], [r["ols_mean_abs_error"]["mean"] for r in rr],
                         yerr=[[r["ols_mean_abs_error"]["mean"] - r["ols_mean_abs_error"]["lo"] for r in rr],
                               [r["ols_mean_abs_error"]["hi"] - r["ols_mean_abs_error"]["mean"] for r in rr]],
                         marker="o", color=col, label=f"OLS, {'DAG' if dag else 'cyclic'}")
        fr = [r for r in rr if r["fiml_mean_abs_error"]]
        axes[2].plot([r["n"] for r in fr], [r["fiml_mean_abs_error"]["mean"] for r in fr], marker="s", ls="--", color=col,
                     label=f"FIML, {'DAG' if dag else 'cyclic'}")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("samples")
    axes[2].set_ylabel("mean |Â − A| on the support")
    axes[2].set_title("Simultaneity bias: OLS vs FIML")
    axes[2].legend(fontsize=7)
    plots.save(fig, fig_path("e11_functional"))

    fig, ax = plots.plt.subplots(figsize=(8, 3.6))
    mm = {k: v for k, v in out["bootstrap"]["mmd"].items() if v is not None}
    mm["DAG structural loop"] = out["loop_gain"]["dag_structural_loop_mmd"]
    plots.bars(ax, list(mm.keys()), list(mm.values()), title="E11 · MMD to real equilibrium data (lower is better)",
               ylabel="RBF MMD²", logy=True, fmt="{:.4f}", rotation=25)
    plots.save(fig, fig_path("e11_bootstrap"))
    save_result("e11_functional", out)
    log("done")
