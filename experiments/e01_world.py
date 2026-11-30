"""E01 — The reality D_f and its data nodes (DL-StarSystem of the 5th order).

Outputs: node table, coverage matrix, rendered samples of every lens, Sobol
total-effect shares of the latent groups per node, Bayes floors of every
combinatoric integration D_T ← S (5 targets × 15 subsets).
"""
import numpy as np

from common import default_world, fig_path, load_data, log, save_result

from creation.viz import plots
from creation.world import all_subsets

if __name__ == "__main__":
    world = default_world()
    data = load_data(world)
    spec = world.spec
    names = spec.names
    log("node table")
    nodes = [{"name": n.name, "modality": n.modality, "shape": list(n.shape), "dimension": n.dim,
              "groups": list(n.groups), "private_dim": n.private_dim, "noise_std": n.noise_std, "cost": n.cost}
             for n in spec.nodes]
    cov = spec.coverage()

    log("sobol shares")
    shares = {n: world.group_sensitivity(n, n=4096) for n in names}

    log("bayes floors of all combinatoric integrations")
    floors = {}
    for t in names:
        others = [m for m in names if m != t]
        for S in all_subsets(others):
            f = world.subset_floor(t, S, n=4096)
            floors[f"{t}<-" + "+".join(S)] = {"target": t, "subset": list(S), "floor": f["floor"],
                                             "hidden_groups": f["hidden_groups"], "noise_share": f["noise_share"],
                                             "private_share": f["private_share"]}

    # -------------------------------------------------------------- figures
    sample = world.sample(8, seed=99)
    fig, axes = plots.plt.subplots(len(names), 8, figsize=(13, 8.2))
    for i, n in enumerate(names):
        for j in range(8):
            plots.sample_panel(axes[i, j], sample["X"][n][j], title=f"{n} ({spec.nodes[i].modality})" if j == 0 else "")
    fig.suptitle("E01 · Eight realisations of reality D_f seen through the five lenses (rows = data nodes)")
    plots.save(fig, fig_path("e01_samples"))

    fig, axes = plots.plt.subplots(1, 2, figsize=(12, 3.6))
    plots.heatmap(axes[0], cov, names, [f"g{g}" for g in range(spec.n_groups)], "Coverage: node i observes group g",
                  fmt="{:.0f}", cmap="Blues", colorbar=False)
    S = np.array([[shares[n].get(f"g{g}", np.nan) for g in range(spec.n_groups)] + [shares[n]["private"]] for n in names])
    plots.heatmap(axes[1], S, names, [f"g{g}" for g in range(spec.n_groups)] + ["private"],
                  "Sobol total-effect share of each latent group", fmt="{:.2f}", cmap="magma_r")
    plots.save(fig, fig_path("e01_coverage_sobol"))

    targets = names
    subsets_by_size = [S for S in all_subsets(["a", "b", "c", "d"])]
    M = np.zeros((len(targets), len(subsets_by_size)))
    col_labels = []
    for k, S in enumerate(subsets_by_size):
        col_labels.append("".join(S))
    for i, t in enumerate(targets):
        others = [m for m in names if m != t]
        letter = dict(zip(["a", "b", "c", "d"], others))
        for k, S in enumerate(subsets_by_size):
            M[i, k] = floors[f"{t}<-" + "+".join(letter[c] for c in S)]["floor"]
    fig, ax = plots.plt.subplots(figsize=(13, 3.6))
    plots.heatmap(ax, M, targets, col_labels, "Bayes floor of D_T ← S (columns: subsets of the 4 other nodes in "
                  "index order a<b<c<d)", fmt="{:.3f}", cmap="viridis_r", log=True, fontsize=6.2)
    plots.save(fig, fig_path("e01_floors"))

    stats = {n: {"train_mean": float(data.raw["train"][n].mean()), "train_std": float(data.raw["train"][n].std()),
                 "dimension": int(np.prod(data.raw["train"][n].shape[1:]))} for n in names}
    save_result("e01_world", {"nodes": nodes, "coverage": cov, "groups": spec.n_groups, "group_dim": spec.group_dim,
                              "entanglement": spec.entanglement, "sobol": shares, "floors": floors,
                              "data_sizes": data.sizes, "n_extra_codes": 80000, "stats": stats,
                              "total_dimension": int(sum(n.dim for n in spec.nodes))})
    log("done")
