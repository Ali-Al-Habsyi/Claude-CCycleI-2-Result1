"""E10 — DLClusterSystem with 32 data nodes: learning to the 6th order.

The dataspace distance between nodes is learned (symmetrised predictability
R² of affine interlinks); agglomerative clustering recovers the merge tree,
which is compared with the hidden hierarchy of the reality (8 clusters, 4
pairs, 2 quads) by the adjusted Rand index.  Every internal vertex of the
learned tree and of the balanced H-tree becomes an interlink node (Y-merge
autoencoder), and the information retained by the k-th order is measured.
"""
import numpy as np
from scipy.cluster.hierarchy import dendrogram

from common import fig_path, load_system, log, save_result

from creation.crossdl import (HierarchicalCluster, adjusted_rand_index, agglomerate, cut, dataspace_distance,
                              merges_from_linkage, ridge_r2_matrix)
from creation.graph import h_tree
from creation.star.starsystemization import apply_affine, fit_ridge
from creation.viz import plots


def htree_merges(n):
    merges, ids, nxt = [], list(range(n)), n
    for level in h_tree(n):
        new_ids = []
        for a, b in level:
            if a == b:
                new_ids.append(ids[a])
                continue
            merges.append((nxt, ids[a], ids[b], float(len(merges))))
            new_ids.append(nxt)
            nxt += 1
        ids = new_ids
    return merges


def loo_r2(codes, target, sources):
    W, c = fit_ridge(np.concatenate([codes[s]["train"] for s in sources], 1), codes[target]["train"], 1e-3)
    pred = apply_affine(np.concatenate([codes[s]["test"] for s in sources], 1), W, c)
    Y = codes[target]["test"]
    return float(1 - np.sum((pred - Y) ** 2) / np.sum((Y - Y.mean(0)) ** 2))


if __name__ == "__main__":
    world, data, links, codes, bank = load_system("cluster32")
    names = world.spec.names
    n = len(names)
    cd = {nm: {s: bank.get(nm, s) for s in ("train", "val", "test")} for nm in names}
    log("dataspace distance")
    R2 = ridge_r2_matrix(cd, names)
    D = dataspace_distance(R2)
    Z = agglomerate(D, "average")
    truth = {"clusters (8)": [i // 4 for i in range(n)], "pairs (4)": [i // 8 for i in range(n)],
             "quads (2)": [i // 16 for i in range(n)]}
    ari = {k: adjusted_rand_index(cut(Z, len(set(v))), v) for k, v in truth.items()}
    log(f"ARI {ari}")

    log("hierarchical interlink nodes")
    learned = HierarchicalCluster(names, merges_from_linkage(Z, n), d_code=24, hidden=128, seed=0).fit(cd)
    balanced = HierarchicalCluster(names, htree_merges(n), d_code=24, hidden=128, seed=0).fit(cd)
    ret_learned = learned.retention_by_order()
    ret_balanced = balanced.retention_by_order()
    log(f"retention learned {ret_learned} balanced {ret_balanced}")

    rng = np.random.default_rng(0)
    loo = []
    for i, t in enumerate(names):
        mates = [names[j] for j in range(n) if j // 4 == i // 4 and j != i]
        pair_mates = [names[j] for j in range(n) if j // 8 == i // 8 and j // 4 != i // 4][:3]
        others = [names[j] for j in range(n) if j // 8 != i // 8]
        rnd = list(rng.choice(others, size=3, replace=False))
        loo.append({"target": t, "cluster_mates": loo_r2(cd, t, mates), "pair_mates": loo_r2(cd, t, pair_mates),
                    "random_far": loo_r2(cd, t, rnd), "all_others": loo_r2(cd, t, [m for m in names if m != t])})
    summary = {k: float(np.mean([r[k] for r in loo])) for k in ("cluster_mates", "pair_mates", "random_far", "all_others")}

    fig, axes = plots.plt.subplots(1, 3, figsize=(17, 5))
    order = dendrogram(Z, no_plot=True)["leaves"]
    plots.heatmap(axes[0], D[np.ix_(order, order)], [names[i] for i in order], [names[i] for i in order],
                  "Learned dataspace distance (dendrogram order)", annotate=False, cmap="magma")
    dendrogram(Z, labels=names, ax=axes[1], leaf_rotation=90, leaf_font_size=6, color_threshold=0.7 * Z[:, 2].max())
    axes[1].set_title("Recovered merge tree (ARI: " + ", ".join(f"{k} {v:.2f}" for k, v in ari.items()) + ")", fontsize=8)
    axes[1].grid(False)
    ks = sorted(set(ret_learned) | set(ret_balanced))
    axes[2].plot(list(ret_learned.keys()), list(ret_learned.values()), marker="o", label="learned tree")
    axes[2].plot(list(ret_balanced.keys()), list(ret_balanced.values()), marker="s", label="balanced H-tree")
    axes[2].set_xlabel("interlink order k (ancestor height)")
    axes[2].set_ylabel("NMSE reconstructing a leaf code from its ancestor")
    axes[2].set_yscale("log")
    axes[2].set_title("Learning to the k-th order: information retention")
    axes[2].legend()
    plots.save(fig, fig_path("e10_cluster"))

    fig, ax = plots.plt.subplots(figsize=(7, 3.6))
    plots.bars(ax, list(summary.keys()), list(summary.values()), title="E10 · Inferring a node (ridge, R², test)",
               ylabel="mean R²", rotation=0)
    plots.save(fig, fig_path("e10_neighbourhoods"))
    save_result("e10_cluster", {"ari": ari, "R2": R2, "distance": D, "retention_learned": ret_learned,
                                "retention_balanced": ret_balanced, "loo": loo, "loo_summary": summary,
                                "linkage": Z, "merge_nodes": len(learned.merges)})
    log("done")
