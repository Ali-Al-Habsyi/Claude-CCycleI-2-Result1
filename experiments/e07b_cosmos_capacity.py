"""E07b — Capacity of the DLCosmos: interlink-node width × aggregator.

E07 trains the document-exact DLCosmos (3 data nodes A, C, E; first-order
interlink nodes B, D, F of width 30; terminals G, H, I).  With the
concatenation aggregator ⊕ every in-neighbour of a node writes only its own
block of the node's state ("delegation split"), so an interlink node of width
w gives each source only ≈ w/5 tanh units.  This experiment varies the
interlink width for both aggregators — concatenation w ∈ {30, 64, 128}, sum
w ∈ {16, 30, 64} (a summing node of width w costs ≈ n_in times more parameters)
— and trains every configuration with the implicit (adjoint) gradient,
measuring leave-one-out inference of each data node from the other two in code
and data space as a function of the parameter count.

Usage: ``python e07b_cosmos_capacity.py [concat|sum|all|merge]`` — the two
aggregator halves can run in parallel; ``merge`` combines them and plots.
"""
import sys
import time

import numpy as np

from common import fig_path, load_result, load_system, log, save_result

from creation.analysis import audit, summarize_audit
from creation.cosmos import CosmosTrainer
from e07_cosmos import MAP, TERM, build, cosmos_data
from creation.viz import plots

WIDTHS = {"concat": (30, 64, 128), "sum": (16, 30, 64)}
STEPS = 1500
BATCH = 128
TRAIN_TOL = 1e-4   # fixed-point / adjoint tolerance during training (evaluation solves to 1e-6)


def run(aggs):
    world, data, links, codes, bank = load_system("star5")
    cd = cosmos_data(bank, data)
    rows, audits = [], []
    for agg in aggs:
        for w in WIDTHS[agg]:
            dims = {"A": 16, "C": 16, "E": 16, "B": w, "D": w, "F": w, "G": 24, "H": 24, "I": 24}
            cm = build(agg, dims, seed=11)
            init = {k: p.data.copy() for k, p in cm.named_parameters()}
            tr = CosmosTrainer(cm, cd, ["A", "C", "E"], ["B", "D", "F"], TERM, lr=3e-3, seed=11)
            t0 = time.time()
            hist = tr.train("implicit", STEPS, batch=BATCH, eval_every=250, cfg={"tol": TRAIN_TOL})
            secs = time.time() - t0
            ev = tr.evaluate("test", max_samples=2000)
            dec = {}
            for node, nm in MAP.items():
                obs_set = [n for n in ("A", "C", "E") if n != node]
                obs, U, _t = tr.make_task(np.arange(2000), obs_set, "test")
                Xs, _info = tr.infer(obs, U)
                dec[nm] = float(data.nmse(nm, links[nm].decode_array(bank.raw(nm, (Xs[node] / 0.5).astype(np.float32))), "test"))
            rows.append({"aggregator": agg, "width": w, "params": cm.num_parameters(), "seconds": secs,
                         "mean_code_nmse": ev["mean_nmse"], "code_nmse_loo": ev["per_set"], "data_nmse": dec,
                         "fallbacks": tr.fallbacks, "final_spectral_radius": hist["spectral_radius"][-1],
                         "curve": {"step": hist["step"], "val_nmse": hist["val_nmse"]},
                         "converged_fraction": ev["converged_fraction"]})
            audits += audit(init, {k: p.data for k, p in cm.named_parameters()}, model=f"cosmos-capacity:{agg}/w{w}")
            log(f"{agg} w={w}: params {cm.num_parameters()} mean code NMSE {ev['mean_nmse']:.4f} data {dec} ({secs:.0f}s)")
    return rows, audits


def merge():
    rows, audits = [], []
    for part in ("concat", "sum"):
        r = load_result(f"e07b_part_{part}")
        rows += r["rows"]
        audits += r["audit"]
    base = load_result("e07_cosmos")["baseline_direct_fusion"]
    fig, axes = plots.plt.subplots(1, 3, figsize=(17, 4.3))
    for j, nm in enumerate(("D1", "D2", "D5")):
        ax = axes[j]
        for k, agg in enumerate(("concat", "sum")):
            rr = sorted([r for r in rows if r["aggregator"] == agg], key=lambda r: r["params"])
            ax.plot([r["params"] for r in rr], [r["data_nmse"][nm] for r in rr], marker="o", color=plots.PALETTE[k],
                    label=f"⊕ = {agg}")
            for r in rr:
                ax.annotate(f"w={r['width']}", (r["params"], r["data_nmse"][nm]), fontsize=6, xytext=(3, 3),
                            textcoords="offset points")
        ax.axhline(base[nm], color="k", ls="--", lw=1, label="direct star fusion (E04)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("cosmos parameters")
        ax.set_ylabel(f"test data NMSE of {nm} ← other two")
        ax.set_title(f"E07b · DLCosmos capacity: {nm}")
        ax.legend(fontsize=7)
    plots.save(fig, fig_path("e07b_capacity"))
    save_result("e07b_cosmos_capacity", {"rows": rows, "baseline_direct_fusion": base, "widths": WIDTHS,
                                         "steps": STEPS, "batch": BATCH, "train_tol": TRAIN_TOL,
                                         "audit_summary": summarize_audit(audits), "audit": audits})


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg in ("concat", "sum"):
        rows, audits = run([arg])
        save_result(f"e07b_part_{arg}", {"rows": rows, "audit": audits})
    elif arg == "all":
        for agg in ("concat", "sum"):
            rows, audits = run([agg])
            save_result(f"e07b_part_{agg}", {"rows": rows, "audit": audits})
        merge()
    else:
        merge()
    log("done")
