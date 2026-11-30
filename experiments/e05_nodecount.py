"""E05 — Variability of the data-node count (3 … 32 nodes).

A 32-node reality with random coverage is grown node by node ("automate
StarSystemExpansion").  For every system size N one masked-fusion interlink
(amortised over all 2^(N−1) − 1 subsets) infers each of three target nodes.
Outputs: test NMSE vs N with Bayes floors, combinatorial growth (links,
subsets, interlink nodes), parameters and time, amortised vs dedicated models.
"""
import time

import numpy as np

from common import fig_path, load_system, log, save_result

from creation.analysis import summarize_audit, audit
from creation.graph import count_combinatoric_integrations, regular_line_graph_sequence
from creation.optim import TrainConfig
from creation.star import DLStarSystem
from creation.viz import plots

NS = [3, 4, 5, 6, 8, 12, 16, 24, 32]
TARGETS = ["D1", "D2", "D3"]

if __name__ == "__main__":
    world, data, links, codes, bank = load_system("random32")
    names = world.spec.names
    rows, audits = [], []
    rng = np.random.default_rng(0)
    for N in NS:
        system = names[:N]
        star = DLStarSystem(data, links, bank, hidden=256, seed=N)
        for t in TARGETS:
            sources = [m for m in system if m != t]
            t0 = time.time()
            steps = 3000 if N <= 8 else 5000
            model, srcs, hist = star.train_masked_fusion(t, sources, TrainConfig(steps=steps, lr=1e-3, batch_size=256,
                                                                                    eval_every=500, warmup=200), seed=N)
            secs = time.time() - t0
            full = star.evaluate_masked(model, srcs, t, srcs, "test", decode=True)
            floor = world.subset_floor(t, sources, n=2048)["floor"]
            half = []
            for _ in range(3):
                k = max(1, len(srcs) // 2)
                sub = list(rng.choice(srcs, size=k, replace=False))
                ev = star.evaluate_masked(model, srcs, t, sub, "test", decode=False)
                half.append({"subset": sub, "latent_nmse": ev["latent_nmse"],
                             "floor": world.subset_floor(t, sub, n=1024)["floor"]})
            covered = set().union(*[set(world.spec.nodes[world.node_index[s]].groups) for s in sources])
            tg = set(world.spec.nodes[world.node_index[t]].groups)
            row = {"N": N, "target": t, "data_nmse_test": full["data_nmse"], "latent_nmse_test": full["latent_nmse"],
                   "floor": floor, "target_groups_covered": len(tg & covered) / len(tg), "params": model.num_parameters(),
                   "seconds": secs, "half_subsets": half}
            rows.append(row)
            log(f"N={N:2d} {t}: data NMSE {full['data_nmse']:.4f} floor {floor:.4f} coverage {row['target_groups_covered']:.2f}")
        # amortised vs dedicated model on the full set (validity of masked fusion)
        if N in (5, 12):
            for t in TARGETS[:1]:
                sources = [m for m in system if m != t]
                r = star.train_link(sources, t, "mlp", TrainConfig(steps=4000, lr=2e-3, batch_size=256, eval_every=500))
                audits += r["audit"]
                rows.append({"N": N, "target": t, "dedicated": True, "data_nmse_test": r["data_nmse_test"],
                             "latent_nmse_test": r["latent_nmse_test"], "params": r["params"], "seconds": r["seconds"]})

    growth = [count_combinatoric_integrations(n) for n in NS]
    for g, n in zip(growth, NS):
        seq = regular_line_graph_sequence(n, 2)
        g["order1_interlink_nodes"] = seq[1]["vertices"] if len(seq) > 1 else 0
        g["order2_interlink_nodes"] = seq[2]["vertices"] if len(seq) > 2 else 0

    amort = [r for r in rows if not r.get("dedicated")]
    fig, axes = plots.plt.subplots(1, 3, figsize=(16, 4.2))
    for k, t in enumerate(TARGETS):
        rr = [r for r in amort if r["target"] == t]
        axes[0].plot([r["N"] for r in rr], [r["data_nmse_test"] for r in rr], marker="o", color=plots.PALETTE[k], label=f"{t} achieved")
        axes[0].plot([r["N"] for r in rr], [r["floor"] for r in rr], ls="--", color=plots.PALETTE[k], label=f"{t} floor")
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("data-node count N")
    axes[0].set_ylabel("test NMSE (all N−1 sources)")
    axes[0].set_title("E05 · Inference error vs number of data nodes")
    axes[0].legend(fontsize=7)
    for key, lab in (("directed_links", "directed links N(N−1)"), ("subsets", "subsets 2^(N−1)−1"),
                     ("order1_interlink_nodes", "1st-order interlink nodes"), ("order2_interlink_nodes", "2nd-order interlink nodes")):
        axes[1].plot(NS, [max(g[key], 1) for g in growth], marker="o", label=lab)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("N")
    axes[1].set_title("Combinatorial growth of the star system")
    axes[1].legend(fontsize=7)
    axes[2].plot([r["N"] for r in amort if r["target"] == "D1"], [r["params"] for r in amort if r["target"] == "D1"], marker="o",
                 label="masked-fusion params")
    axes[2].plot([r["N"] for r in amort if r["target"] == "D1"], [r["seconds"] for r in amort if r["target"] == "D1"], marker="s",
                 label="train seconds")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("N")
    axes[2].set_title("Cost of one amortised integration model")
    axes[2].legend()
    plots.save(fig, fig_path("e05_nodecount"))
    save_result("e05_nodecount", {"rows": rows, "growth": growth, "audit_summary": summarize_audit(audits) if audits else {},
                                  "world": {"n_groups": world.spec.n_groups, "coverage": world.spec.coverage()}})
    log("done")
