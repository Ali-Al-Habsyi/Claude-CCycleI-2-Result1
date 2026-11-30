"""E00 — Learnability calibration of the synthetic reality (recorded measurements).

The world generator went through eight design iterations before cross-node
inference became learnable.  The measurements below were produced with the
diagnostic scripts of the calibration phase (same library code, see
docs/DESIGN_NOTES.md); this script stores them as a result file and draws the
calibration figure.  Task: infer D1 (vision) from D2 (sound) + D5 (graph),
test NMSE in data space vs. the Sobol/Bayes floor of the world.
"""
from common import fig_path, save_result

import numpy as np

from creation.viz import plots

STAGES = [
    {"stage": 1, "label": "entangled lenses\n(2-layer nets, 3-d groups)", "codes": "CNN AE (12k)", "nmse": 0.876, "floor": 0.012,
     "note": "dense random tanh parameter nets entangle all groups; MLP interlink, 12k samples"},
    {"stage": 2, "label": "per-object lenses\n(exchangeable objects)", "codes": "PCA (20k)", "nmse": 0.755, "floor": 0.017,
     "note": "each latent group drives one object, but objects are exchangeable (same parameter ranges)"},
    {"stage": 3, "label": "identifiable objects\n(own band/region)", "codes": "PCA (20k)", "nmse": 0.520, "floor": 0.025,
     "note": "inverse map alone (D2+D5 → latent) improved from 0.240 to 0.065"},
    {"stage": 4, "label": "+ injective parameter\nnets", "codes": "MLP AE (20k)", "nmse": 0.568, "floor": 0.030,
     "note": "train 0.245 vs. test 0.503 (latent): data-limited"},
    {"stage": 5, "label": "deeper / longer link\n(20k)", "codes": "MLP AE (20k)", "nmse": 0.795, "floor": 0.030,
     "note": "memorisation: train 0.017, test 0.79"},
    {"stage": 6, "label": "100k simulated\nsamples (3-d groups)", "codes": "MLP AE (100k)", "nmse": 0.315, "floor": 0.031,
     "note": "data scaling 20k → 100k: 0.79 → 0.27 (latent)"},
    {"stage": 7, "label": "2-d groups\n(100k)", "codes": "MLP AE (100k)", "nmse": 0.153, "floor": 0.047, "note": ""},
    {"stage": 8, "label": "1-d groups\n(100k)", "codes": "MLP AE (100k)", "nmse": 0.141, "floor": 0.141,
     "note": "reaches the Bayes floor (private factors 14 % of variance)"},
    {"stage": 9, "label": "final: 1-d groups,\nprivate scale 0.03", "codes": "MLP AE (100k)", "nmse": 0.045, "floor": 0.0245,
     "note": "4k-step link in 16 s; other targets: D2 0.0086/0.0066, D3 0.018/0.014, D4 0.0032/0.0026"},
]

if __name__ == "__main__":
    fig, ax = plots.plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(STAGES))
    ax.bar(x - 0.18, [s["nmse"] for s in STAGES], width=0.36, label="achieved test NMSE", color=plots.PALETTE[0])
    ax.bar(x + 0.18, [s["floor"] for s in STAGES], width=0.36, label="Bayes floor", color=plots.PALETTE[2])
    ax.set_xticks(x)
    ax.set_xticklabels([s["label"] for s in STAGES], fontsize=7)
    ax.set_yscale("log")
    ax.set_ylabel("test NMSE (log)")
    ax.set_title("E00 · Learnability calibration of the synthetic reality: D1 ← (D2, D5)")
    ax.legend()
    plots.save(fig, fig_path("e00_calibration"))
    save_result("e00_calibration", {"task": "D1 <- (D2, D5)", "stages": STAGES})
    print("saved")
