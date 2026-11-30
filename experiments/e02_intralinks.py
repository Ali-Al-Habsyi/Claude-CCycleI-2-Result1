"""E02 — Intralinks: CNN (vision, sound), CNN-RNN (time series), MLP (vector, graph).

Outputs: test reconstruction NMSE per node, learning curves, reconstructions,
code statistics (effective rank / participation ratio), parameter audit.
"""
import json
import os

import numpy as np

from common import fig_path, intralink_audit, intralink_dir, load_system, log, save_result

from creation.analysis import effective_rank, participation_ratio, summarize_audit
from creation.viz import plots

if __name__ == "__main__":
    world, data, links, codes, bank = load_system("star5")
    names = world.spec.names
    rows, hists = [], {}
    for n in names:
        rec = links[n].decode_array(codes[n]["test"])
        per = data.per_sample_nmse(n, rec, "test")
        h = json.load(open(os.path.join(intralink_dir(world), f"{n}_history.json")))
        hists[n] = h
        c = codes[n]["train"][:20000]
        rows.append({"node": n, "modality": links[n].modality, "architecture": links[n].arch,
                     "input_dim": links[n].dim, "latent_dim": int(codes[n]["test"].shape[1]),
                     "parameters": links[n].num_parameters(), "test_nmse": data.nmse(n, rec, "test"),
                     "test_nmse_p95": float(np.quantile(per, 0.95)), "train_seconds": h["train_seconds"],
                     "steps": h["train_config"]["steps"], "code_effective_rank": effective_rank(c - c.mean(0)),
                     "code_participation_ratio": participation_ratio(c)})
        log(f"{n}: test NMSE {rows[-1]['test_nmse']:.4f}")
    audit_rows = intralink_audit(world)

    fig, ax = plots.plt.subplots(figsize=(7, 4))
    plots.curves(ax, {f"{n} ({links[n].arch})": hists[n]["step"] for n in names},
                 {f"{n} ({links[n].arch})": hists[n]["val_loss"] for n in names},
                 "E02 · Intralink validation reconstruction NMSE", "step", "val NMSE", logy=True)
    plots.save(fig, fig_path("e02_curves"))

    fig, axes = plots.plt.subplots(2, len(names) * 2, figsize=(16, 3.8))
    for i, n in enumerate(names):
        x = data.shaped(n, "test")[:2]
        r = links[n].decode_array(codes[n]["test"][:2]).reshape(x.shape)
        for k in range(2):
            plots.sample_panel(axes[k, 2 * i], x[k], f"{n} original" if k == 0 else "")
            plots.sample_panel(axes[k, 2 * i + 1], r[k], f"{n} reconstruction" if k == 0 else "")
    fig.suptitle("E02 · Intralink reconstructions on the test split (order −1 → order 0 → order −1)")
    plots.save(fig, fig_path("e02_reconstructions"))

    save_result("e02_intralinks", {"rows": rows, "audit_summary": summarize_audit(audit_rows), "audit": audit_rows,
                                   "histories": {n: {k: hists[n][k] for k in ("step", "val_loss", "train_loss")}
                                                 for n in names}})
    log("done")
