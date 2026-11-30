"""E04 — Combinatoric integration "D1 ← D5, D1 ← (D2, D3), …, D1 ← (D2, D3, D4, D5)".

For every target node and every non-empty subset of the other four nodes a
fusion interlink is trained (5 × 15 = 75 models).  Then: synergy of pairs,
multi-hop paths (D_a → D_b → D_T vs. D_a → D_T vs. (D_a, D_b) → D_T),
agreement with the Bayes floors, and end-to-end fine-tuning of the full
integration (fusion + target decoder on the data-space loss) — the headline
inference test errors.
"""
import itertools
import os
import time

import numpy as np

from common import ARTIFACTS, fig_path, load_result, load_system, log, save_result

from creation.analysis import bootstrap_ci, pearson, spearman, summarize_audit
from creation.optim import TrainConfig
from creation.star import DLStarSystem
from creation.viz import plots
from creation.world import all_subsets

if __name__ == "__main__":
    world, data, links, codes, bank = load_system("star5")
    names = world.spec.names
    floors = load_result("e01_world")["floors"]
    star = DLStarSystem(data, links, bank, hidden=256, seed=5)
    cfg = TrainConfig(steps=4000, lr=2e-3, batch_size=256, eval_every=500, warmup=100)
    table, audits, models, preds = [], [], {}, {}
    t0 = time.time()
    for t in names:
        others = [m for m in names if m != t]
        for S in all_subsets(others):
            r = star.train_link(list(S), t, "mlp", cfg, decode=True)
            key = f"{t}<-" + "+".join(S)
            table.append({"target": t, "subset": list(S), "size": len(S), "key": key,
                          "latent_nmse_test": r["latent_nmse_test"], "latent_nmse_val": r["latent_nmse_val"],
                          "data_nmse_test": r["data_nmse_test"], "data_nmse_val": r["data_nmse_val"],
                          "floor": floors[key]["floor"], "params": r["params"], "seconds": r["seconds"]})
            audits += r["audit"]
            models[key] = r["model"]
            preds[key] = (r["pred_val"], r["pred_test"])
            log(f"{key:22s} data NMSE {r['data_nmse_test']:.4f} floor {floors[key]['floor']:.4f}")
    np.savez(os.path.join(ARTIFACTS, "e04_predictions.npz"),
             **{f"{k}__val": v[0] for k, v in preds.items()}, **{f"{k}__test": v[1] for k, v in preds.items()})
    by_key = {row["key"]: row for row in table}

    # ------------------------------------------------------------- synergy
    synergy = {}
    for t in names:
        others = [m for m in names if m != t]
        M = np.full((4, 4), np.nan)
        for (i, a), (j, b) in itertools.combinations(list(enumerate(others)), 2):
            G = lambda S: 1.0 - by_key[f"{t}<-" + "+".join(S)]["data_nmse_test"]  # noqa: E731
            pair = sorted([a, b], key=names.index)
            M[i, j] = M[j, i] = G(pair) - G([a]) - G([b])
        synergy[t] = {"others": others, "matrix": M}

    # --------------------------------------------------------------- paths
    paths = []
    for t in names:
        others = [m for m in names if m != t]
        for a, b in itertools.permutations(others, 2):
            chain = star.path_codes([a, b, t], "mlp", "test")
            pair = sorted([a, b], key=names.index)
            paths.append({"target": t, "path": f"{a}→{b}→{t}", "chain_data_nmse": star.data_nmse(t, chain, "test"),
                          "direct_data_nmse": by_key[f"{t}<-{a}"]["data_nmse_test"],
                          "via_data_nmse": by_key[f"{t}<-{b}"]["data_nmse_test"],
                          "fusion_data_nmse": by_key[f"{t}<-" + "+".join(pair)]["data_nmse_test"]})

    # ---------------------------------------------------- end-to-end tuning
    e2e = {}
    for t in names:
        others = [m for m in names if m != t]
        key = f"{t}<-" + "+".join(others)
        r = star.finetune_end_to_end(t, others, models[key],
                                     TrainConfig(steps=1500, lr=3e-4, batch_size=128, eval_every=250, warmup=50))
        ci = bootstrap_ci(r["per_sample"])
        e2e[t] = {"sources": others, "data_nmse_before": r["data_nmse_before"], "data_nmse_test": r["data_nmse_test"],
                  "ci95": [ci["lo"], ci["hi"]], "floor": floors[key]["floor"], "per_sample_p50": float(np.median(r["per_sample"])),
                  "per_sample_p95": float(np.quantile(r["per_sample"], 0.95)),
                  "history": {k: r["history"][k] for k in ("step", "val_loss")}}
        np.save(os.path.join(ARTIFACTS, f"e04_e2e_pred_{t}.npy"), r["prediction"][:16])
        log(f"E2E {t}: {r['data_nmse_before']:.4f} → {r['data_nmse_test']:.4f} (floor {floors[key]['floor']:.4f})")

    # ------------------------------------------------------------- figures
    subsets4 = all_subsets(["a", "b", "c", "d"])
    M = np.zeros((len(names), len(subsets4)))
    Fl = np.zeros_like(M)
    for i, t in enumerate(names):
        others = [m for m in names if m != t]
        letter = dict(zip("abcd", others))
        for k, S in enumerate(subsets4):
            key = f"{t}<-" + "+".join(letter[c] for c in S)
            M[i, k] = by_key[key]["data_nmse_test"]
            Fl[i, k] = by_key[key]["floor"]
    cols = ["".join(S) for S in subsets4]
    fig, axes = plots.plt.subplots(2, 1, figsize=(13, 6.5))
    plots.heatmap(axes[0], M, names, cols, "Achieved test NMSE of D_T ← S (a<b<c<d are the other nodes in index order)",
                  fmt="{:.3f}", log=True, fontsize=6.5)
    plots.heatmap(axes[1], M / Fl, names, cols, "Ratio achieved / Bayes floor", fmt="{:.2f}", cmap="magma_r",
                  fontsize=6.5)
    plots.save(fig, fig_path("e04_subsets"))

    x = np.array([r["floor"] for r in table])
    y = np.array([r["data_nmse_test"] for r in table])
    fig, axes = plots.plt.subplots(1, 2, figsize=(12, 4.4))
    plots.scatter_identity(axes[0], x, y, None, f"All 75 integrations: achieved vs floor (Spearman ρ="
                           f"{spearman(x, y)['rho']:.3f})", "Bayes floor", "test NMSE", log=True)
    sizes = sorted(set(r["size"] for r in table))
    plots.violin(axes[1], [[r["data_nmse_test"] for r in table if r["size"] == s] for s in sizes],
                 [f"|S|={s}" for s in sizes], "Test NMSE by number of integrated nodes", "test NMSE", logy=True)
    plots.save(fig, fig_path("e04_floor_scatter"))

    fig, axes = plots.plt.subplots(1, len(names), figsize=(17, 3.4))
    for ax, t in zip(axes, names):
        plots.heatmap(ax, synergy[t]["matrix"], synergy[t]["others"], synergy[t]["others"], f"synergy for {t}",
                      fmt="{:+.2f}", cmap="RdBu", vmin=-1, vmax=1, colorbar=False)
    fig.suptitle("E04 · Pair synergy G(ab) − G(a) − G(b), G = 1 − NMSE (red: redundant, blue: complementary)")
    plots.save(fig, fig_path("e04_synergy"))

    fig, ax = plots.plt.subplots(figsize=(11, 4))
    lab = [p["path"] for p in paths if p["target"] == "D1"]
    vals = np.array([[p["direct_data_nmse"], p["chain_data_nmse"], p["fusion_data_nmse"]] for p in paths if p["target"] == "D1"])
    xs = np.arange(len(lab))
    for k, (nm, c) in enumerate(zip(["direct a→T", "chain a→b→T", "fusion (a,b)→T"], plots.PALETTE)):
        ax.bar(xs + (k - 1) * 0.27, vals[:, k], width=0.27, label=nm, color=c)
    ax.set_xticks(xs)
    ax.set_xticklabels(lab, rotation=45, ha="right")
    ax.set_ylabel("test NMSE")
    ax.set_title("E04 · Multi-hop inference of D1: 'try D_a → D1 … D_a → D_b → D1' vs fusion")
    ax.legend()
    plots.save(fig, fig_path("e04_paths_D1"))

    fig, ax = plots.plt.subplots(figsize=(8, 3.8))
    plots.bars(ax, names, [e2e[t]["data_nmse_test"] for t in names], [e2e[t]["ci95"] for t in names],
               "E04 · Full integration D_T ← (all others), end-to-end tuned: test NMSE (95% CI) vs Bayes floor",
               "test NMSE", fmt="{:.4f}", rotation=0)
    ax.scatter(range(len(names)), [e2e[t]["floor"] for t in names], color="black", marker="_", s=600, zorder=5,
               label="Bayes floor")
    ax.legend()
    plots.save(fig, fig_path("e04_full_integration"))

    fig, axes = plots.plt.subplots(3, len(names), figsize=(14, 7))
    for i, t in enumerate(names):
        truth = data.shaped(t, "test")[:1]
        pred = np.load(os.path.join(ARTIFACTS, f"e04_e2e_pred_{t}.npy"))[:1].reshape(truth.shape)
        single = star.decode(t, preds[f"{t}<-" + [m for m in names if m != t][0]][1][:1])
        plots.sample_panel(axes[0, i], truth[0], f"{t} truth")
        plots.sample_panel(axes[1, i], pred[0], f"{t} ← all others")
        plots.sample_panel(axes[2, i], single.reshape(truth.shape)[0], f"{t} ← one node")
    fig.suptitle("E04 · Inferred data nodes on the test split (rows: truth / full integration / single source)")
    plots.save(fig, fig_path("e04_inferred_examples"))

    rho = spearman(x, y)
    save_result("e04_combinatorics", {
        "table": table, "synergy": {t: {"others": v["others"], "matrix": v["matrix"]} for t, v in synergy.items()},
        "paths": paths, "end_to_end": e2e, "spearman_floor": rho, "pearson_floor": pearson(x, y),
        "mean_ratio_to_floor": float(np.mean(y / x)), "total_seconds": time.time() - t0,
        "audit_summary": summarize_audit(audits), "audit": audits[:400],
    })
    log("done")
