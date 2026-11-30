"""E03 — Pairwise directed interlinks D_i → D_j and the variability of interlinks.

Six interlink families (linear, mlp, resmlp, gated, lowrank, cnnrnn) are trained
for all 20 directed pairs of the 5-node star.  Outputs: latent and data-space
NMSE matrices, family comparison, asymmetry of predictability explained by
the Bayes floors, star graph coloured by link quality, parameter audit.
"""
import time

import numpy as np

from common import fig_path, load_result, load_system, log, save_result

from creation.analysis import spearman, summarize_audit
from creation.optim import TrainConfig
from creation.star import LINK_FAMILIES, DLStarSystem
from creation.viz import plots

if __name__ == "__main__":
    world, data, links, codes, bank = load_system("star5")
    names = world.spec.names
    n = len(names)
    floors_all = load_result("e01_world")["floors"]
    F = np.full((n, n), np.nan)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i != j:
                F[i, j] = floors_all[f"{b}<-{a}"]["floor"]
    cfg = TrainConfig(steps=2500, lr=2e-3, batch_size=256, eval_every=500, warmup=100)
    results, audits = {}, []
    for fam in LINK_FAMILIES:
        t0 = time.time()
        star = DLStarSystem(data, links, bank, hidden=256, seed=11)
        res = star.pairwise(fam, cfg, decode=True)
        res["wall_seconds"] = time.time() - t0
        audits += res.pop("audit")
        results[fam] = res
        log(f"{fam}: mean data NMSE {np.nanmean(res['data_nmse']):.4f} (params {res['params']})")

    mask = ~np.eye(n, dtype=bool)
    best = min(results, key=lambda f: np.nanmean(results[f]["data_nmse"]))
    D = results[best]["data_nmse"]
    asym = (D - D.T)[np.triu_indices(n, 1)]
    fasym = (F - F.T)[np.triu_indices(n, 1)]
    corr_floor = {fam: spearman(F[mask], results[fam]["data_nmse"][mask]) for fam in results}
    family_table = [{"family": fam, "mean_data_nmse": float(np.nanmean(r["data_nmse"])),
                     "median_data_nmse": float(np.nanmedian(r["data_nmse"])),
                     "mean_latent_nmse": float(np.nanmean(r["latent_nmse"])),
                     "mean_gap_to_floor": float(np.nanmean(r["data_nmse"][mask] - F[mask])),
                     "params_total": int(r["params"]), "train_seconds": r["seconds"],
                     "spearman_vs_floor": corr_floor[fam]["rho"]} for fam, r in results.items()]

    # -------------------------------------------------------------- figures
    fig, axes = plots.plt.subplots(2, 3, figsize=(15, 8.4))
    for ax, fam in zip(axes.ravel(), LINK_FAMILIES):
        plots.heatmap(ax, results[fam]["data_nmse"], names, names, f"{fam}: data NMSE of D_row → D_col",
                      fmt="{:.2f}", cmap="viridis_r", vmin=0, vmax=1)
    fig.suptitle("E03 · Directed pairwise interlinks for six interlink families (test split)")
    plots.save(fig, fig_path("e03_pairwise_families"))

    fig, axes = plots.plt.subplots(1, 3, figsize=(15, 4.2))
    plots.heatmap(axes[0], F, names, names, "Bayes floor of D_row → D_col", fmt="{:.2f}", vmin=0, vmax=1)
    plots.scatter_identity(axes[1], F[mask], D[mask], [f"{names[i]}→{names[j]}" for i in range(n) for j in range(n) if i != j],
                           f"{best}: achieved vs floor (ρ={corr_floor[best]['rho']:.2f})", "Bayes floor", "test NMSE")
    plots.scatter_identity(axes[2], fasym, asym, [f"{names[i]}/{names[j]}" for i, j in zip(*np.triu_indices(n, 1))],
                           f"asymmetry NMSE(i→j)−NMSE(j→i) (ρ={spearman(fasym, asym)['rho']:.2f})",
                           "floor asymmetry", "achieved asymmetry", color=plots.PALETTE[1])
    plots.save(fig, fig_path("e03_floor_asymmetry"))

    fig, ax = plots.plt.subplots(figsize=(6.2, 5.4))
    pos = plots.circle_layout(names)
    edges = [(a, b) for a in names for b in names if a != b]
    plots.draw_graph(ax, names, edges, pos, {(a, b): D[names.index(a), names.index(b)] for a, b in edges},
                     title=f"E03 · DL-StarSystem of the 5th order ({best} interlinks, edge = data NMSE)", vmin=0, vmax=1)
    plots.save(fig, fig_path("e03_star_graph"))

    fig, ax = plots.plt.subplots(figsize=(8, 3.8))
    plots.bars(ax, [r["family"] for r in family_table], [r["mean_data_nmse"] for r in family_table],
               title="E03 · Interlink family vs mean pairwise data NMSE", ylabel="mean test NMSE",
               hline=float(np.nanmean(F[mask])), hline_label="mean Bayes floor")
    plots.save(fig, fig_path("e03_families"))

    save_result("e03_interlinks", {
        "names": names, "floor_matrix": F, "families": family_table, "best_family": best,
        "matrices": {fam: {"data_nmse": r["data_nmse"], "latent_nmse": r["latent_nmse"]} for fam, r in results.items()},
        "asymmetry_spearman": spearman(fasym, asym), "audit_summary": summarize_audit(audits), "audit": audits,
    })
    log("done")
