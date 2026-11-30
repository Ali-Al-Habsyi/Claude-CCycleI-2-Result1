"""E17 — obs-CNN: D ↦ (D_1…D_k) ↦ (D_11…D_kk) ↦ … ↦ CombPer, loss configurations.

The obs-CNN_{D_f} is the first convolutional layer of the trained vision
intralink (4 of its filters), compared with a Gabor bank and random filters.
Outputs: decomposition maps, loss matrices L_ij, data-point entanglement per
level (stopping level for a threshold), the vision-entanglement choice
argmin L_ij, and how much of the latent world the state vectors
s = (L_ij) of the decomposition carry (ridge R² of the driving factors).
"""
import numpy as np

from common import fig_path, load_system, log, save_result

from creation.lens import ObsCNN
from creation.star.starsystemization import apply_affine, fit_ridge
from creation.viz import plots

if __name__ == "__main__":
    world, data, links, codes, bank = load_system("star5")
    w1 = links["D1"].encoder.c1.weight.data
    energy = np.sum(w1 ** 2, axis=(1, 2, 3))
    learned = ObsCNN(w1[np.argsort(energy)[::-1][:4]])
    lenses = {"learned (D1 intralink)": learned, "gabor": ObsCNN.gabor(4, 5),
              "random": ObsCNN(np.random.default_rng(0).normal(size=(4, 1, 4, 4)))}
    out = {"lenses": {}}
    imgs = data.shaped("D1", "test")
    for name, lens in lenses.items():
        ent = [lens.until_threshold(imgs[i], threshold=0.6, max_levels=3) for i in range(20)]
        choice = lens.vision_entanglement_choice(imgs[0], level=2)
        states_tr = np.stack([lens.state(x, 2) for x in data.shaped("D1", "train")[:3000]])
        states_te = np.stack([lens.state(x, 2) for x in imgs[:1000]])
        groups = list(world.spec.nodes[0].groups)
        Ztr = data.latents["train"]["z"][:3000, groups, 0]
        Zte = data.latents["test"]["z"][:1000, groups, 0]
        W, b = fit_ridge(states_tr, Ztr, 1e-2)
        pred = apply_affine(states_te, W, b)
        r2 = float(1 - np.sum((pred - Zte) ** 2) / np.sum((Zte - Zte.mean(0)) ** 2))
        out["lenses"][name] = {"entanglement_per_level": np.mean([e["entanglement"] for e in ent], axis=0),
                               "mean_stop_level": float(np.mean([e["stop_level"] for e in ent])),
                               "maps_per_level": ent[0]["maps"], "vision_entanglement_choice": choice,
                               "state_dim": int(states_tr.shape[1]), "state_to_latent_r2": r2}
        log(f"{name}: entanglement {out['lenses'][name]['entanglement_per_level']} state R² {r2:.3f}")

    levels = learned.decompose(imgs[0], 2)
    fig = plots.plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(4, 9)
    ax = fig.add_subplot(gs[0:2, 0:2])
    plots.sample_panel(ax, imgs[0], "observation D")
    for i in range(4):
        plots.sample_panel(fig.add_subplot(gs[0, 2 + i]), levels[0][i], f"D_{i + 1}")
    for i in range(16):
        plots.sample_panel(fig.add_subplot(gs[2 + i // 8, i % 8]), levels[1][i],
                           "D_" + "".join(map(str, ObsCNN.index_tuples(4, 2)[i])))
    ax = fig.add_subplot(gs[0:2, 6:9])
    plots.heatmap(ax, ObsCNN.loss_matrix(levels[1]), ["".join(map(str, t)) for t in ObsCNN.index_tuples(4, 2)],
                  ["".join(map(str, t)) for t in ObsCNN.index_tuples(4, 2)], "Loss configuration L_ij (level 2)",
                  annotate=False, cmap="magma")
    fig.suptitle("E17 · obs-CNN decomposition of a vision observation (CombPer index tuples)")
    plots.save(fig, fig_path("e17_obscnn"))
    save_result("e17_obscnn", out)
    log("done")
