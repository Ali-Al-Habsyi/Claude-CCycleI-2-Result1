"""Re-draw figures from stored results (no retraining).

Usage: python experiments/replot.py e12 e15
"""
import sys

import numpy as np

from common import fig_path, load_result

from creation.viz import plots


def replot_e12():
    r = load_result("e12_starsystemization")
    cka = np.array(r["cka"])
    R2 = np.array(r["interbrain_r2"])
    PD = np.array(r["parameter_distance"])
    labels = [f"{b['config']['optimizer']}·{b['config']['seed']}" for b in r["brains"]]
    iu = np.triu_indices(len(labels), 1)
    fig, axes = plots.plt.subplots(1, 3, figsize=(17, 4.8))
    plots.heatmap(axes[0], cka, labels, labels, "Order 1 → function space: linear CKA of brains", fmt="{:.2f}", cmap="viridis",
                  fontsize=6)
    plots.heatmap(axes[1], R2, labels, labels, "Order 2: R² of affine interlink brain_i → brain_j", fmt="{:.3f}",
                  cmap="viridis", fontsize=6)
    pair_labels = [f"{labels[i].split('·')[0]}/{labels[j].split('·')[0]}" for i, j in zip(*iu)]
    plots.scatter(axes[2], PD[iu], cka[iu], None,
                  f"parameter distance vs CKA (Spearman ρ={r['spearman_param_vs_cka']['rho']:.2f})",
                  "relative parameter-space distance ||θ_i − θ_j|| / √(||θ_i|| ||θ_j||)", "CKA (function space)")
    far = np.argsort(PD[iu])[-3:]
    for k in far:
        axes[2].annotate(pair_labels[k], (PD[iu][k], cka[iu][k]), fontsize=6, xytext=(-40, 6), textcoords="offset points")
    plots.save(fig, fig_path("e12_brains"))


def replot_e15():
    from e15_ooe import population_figure
    r = load_result("e15_ooe")
    population_figure(r["population"], r["summary"])


if __name__ == "__main__":
    for name in sys.argv[1:] or ["e12"]:
        globals()[f"replot_{name}"]()
        print("replotted", name)
