"""E08 — General N-link DLCosmos of the m-th interlink order.

"We require a general expression for an N-link-DLCOSMOS of the m'th interlink
order.  This is highly difficult."  The library builds it for any N and m:
data nodes D1…DN, interlink nodes of orders 1…m (vertex–edge swap), complete
connectivity for m ≤ 1 and hierarchical connectivity for m = 2.  Every system
is trained with implicit (adjoint) gradients on the same budget.
"""
import time

import numpy as np

from common import fig_path, load_system, log, save_result

from creation.analysis import audit, summarize_audit
from creation.cosmos import CosmosTrainer, DLCosmos
from creation.graph import SymbolicCosmos, cosmos_graph
from creation.viz import plots

if __name__ == "__main__":
    world, data, links, codes, bank = load_system("star5")
    rows, audits = [], []
    for N in (3, 4, 5):
        names = world.spec.names[:N]
        cd = {n: {s: 0.5 * bank.get(n, s)[: (20000 if s == "train" else None)].astype(np.float64)
                  for s in ("train", "val", "test")} for n in names}
        for m in (0, 1, 2):
            conn = "complete" if m <= 1 else "hierarchical"
            g = cosmos_graph(N, m, "complete", conn)
            latent = [v for v in g.nodes if v not in names]
            dims = {v: 16 for v in g.nodes}
            acts = {v: ("identity" if v in names else "tanh") for v in g.nodes}
            c = DLCosmos(g, dims, acts, aggregator="sum", init_scale=0.5, seed=N * 10 + m)
            init = {k: p.data.copy() for k, p in c.named_parameters()}
            tr = CosmosTrainer(c, cd, names, latent, lr=3e-3, seed=m)
            t0 = time.time()
            hist = tr.train("implicit", 800, batch=256, eval_every=200, cfg={"max_iter": 200})
            ev = tr.evaluate("test", max_samples=2000)
            sym = SymbolicCosmos(g).counts()
            row = {"N": N, "order": m, "connectivity": conn, "nodes": len(g.nodes), "latent_nodes": len(latent),
                   "matrices": len(g.edges), "params": c.num_parameters(), "loo_mean_code_nmse": ev["mean_nmse"],
                   "loo_per_target": {k: v for k, v in ev["per_set"].items()}, "solver_iterations": ev["solver_iterations"],
                   "converged_fraction": ev["converged_fraction"], "fallbacks": tr.fallbacks, "seconds": time.time() - t0,
                   "sensitivity_equations": sym["sensitivity_equations"], "val_curve": hist["val_nmse"],
                   "final_spectral_radius": hist["spectral_radius"][-1]}
            rows.append(row)
            audits += audit(init, {k: p.data for k, p in c.named_parameters()}, model=f"cosmos-N{N}-m{m}")
            log(f"N={N} m={m}: nodes {row['nodes']} matrices {row['matrices']} LOO NMSE {ev['mean_nmse']:.4f} "
                f"({row['seconds']:.0f}s)")

    fig, axes = plots.plt.subplots(1, 3, figsize=(16, 4.2))
    for N in (3, 4, 5):
        rr = [r for r in rows if r["N"] == N]
        axes[0].plot([r["order"] for r in rr], [r["loo_mean_code_nmse"] for r in rr], marker="o", label=f"N={N}")
        axes[1].plot([r["order"] for r in rr], [r["matrices"] for r in rr], marker="o", label=f"N={N}")
        axes[2].plot([r["order"] for r in rr], [r["sensitivity_equations"] for r in rr], marker="o", label=f"N={N}")
    axes[0].set_ylabel("leave-one-out code NMSE (test)")
    axes[0].set_title("E08 · N-link DLCosmos of the m-th interlink order")
    axes[1].set_ylabel("link matrices |E|")
    axes[1].set_yscale("log")
    axes[1].set_title("Parameter matrices")
    axes[2].set_ylabel("sensitivity equations |V|·|E|")
    axes[2].set_yscale("log")
    axes[2].set_title("Size of the matrix algebra (InnerConvergence)")
    for ax in axes:
        ax.set_xlabel("interlink order m")
        ax.set_xticks([0, 1, 2])
        ax.legend()
    plots.save(fig, fig_path("e08_cosmos_general"))
    save_result("e08_cosmos_general", {"rows": rows, "audit_summary": summarize_audit(audits)})
    log("done")
