"""E20 — Parameter audit: are all learned parameters non-start-values?

Collects the parameter audits recorded by the experiments (intralinks of all
three realities, interlinks, integration models, cosmos systems, brains) and
summarises relative change and fraction of entries that moved away from
their initial values.
"""
import glob
import json
import os

import numpy as np

from common import RESULTS, fig_path, intralink_audit, log, save_result, world_by_name

from creation.analysis import summarize_audit
from creation.viz import plots

if __name__ == "__main__":
    groups = {}
    for name in ("star5", "random32", "cluster32"):
        groups[f"intralinks/{name}"] = intralink_audit(world_by_name(name))
    for path in sorted(glob.glob(os.path.join(RESULTS, "e*.json"))):
        exp = os.path.basename(path)[:-5]
        if exp == "e20_audit" or exp.startswith("e07b_part"):   # partial files of E07b are merged into e07b_cosmos_capacity
            continue
        with open(path) as fh:
            payload = json.load(fh)
        if payload.get("audit"):
            groups[exp] = payload["audit"]
    summary = {k: summarize_audit(v) for k, v in groups.items() if v}
    all_rows = [r for v in groups.values() for r in v]
    total = summarize_audit(all_rows)
    log(f"total: {total['tensors']} tensors, {total['parameters']} parameters, unchanged {total['unchanged_tensors']}")

    fig, axes = plots.plt.subplots(1, 2, figsize=(14, 4.2))
    rel = np.array([r["relative_change"] for r in all_rows])
    axes[0].hist(np.log10(rel + 1e-12), bins=40, color=plots.PALETTE[0])
    axes[0].axvline(np.log10(1e-3), color="black", ls="--", lw=1, label="'unchanged' threshold 10⁻³")
    axes[0].set_xlabel("log10 ||θ − θ₀|| / ||θ₀||")
    axes[0].set_ylabel("parameter tensors")
    axes[0].set_title(f"E20 · {total['tensors']} tensors / {total['parameters']:,} parameters")
    axes[0].legend()
    keys = list(summary.keys())
    plots.bars(axes[1], keys, [summary[k]["fraction_entries_moved"] for k in keys],
               title="Fraction of parameter entries that left their start values", ylabel="fraction moved", fmt="{:.4f}")
    axes[1].set_ylim(0.9, 1.0005)
    plots.save(fig, fig_path("e20_audit"))
    save_result("e20_audit", {"summary": summary, "total": total})
    log("done")
