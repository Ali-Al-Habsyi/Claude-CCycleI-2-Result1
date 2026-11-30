"""E06 — Interlink orders: interlink nodes of interlink nodes (vertex–edge swap).

D1 is inferred from the order-0 codes of {D2, D3, D4, D5} plus all interlink
nodes up to order K, built without labels as Y-merge/Y-split autoencoders
with chain, ring or complete (line-graph) pairing.  The target-labelled
sample size is varied (few-shot regime).  Graph theory: exact growth of the
vertex–edge swap of CBGs of order 2…7 up to order 6.
"""
import time

import numpy as np

from common import fig_path, load_system, log, save_result

from creation.autodiff import Tensor, no_grad
from creation.autodiff import functional as F
from creation.graph import interlink_hierarchy, regular_line_graph_sequence, verify_line_graph_sequence
from creation.nn import MLP
from creation.optim import TrainConfig, train_loop
from creation.star import InterlinkHierarchyModel
from creation.viz import plots

TARGET = "D1"
OBSERVED = ["D2", "D3", "D4", "D5"]
SAMPLE_SIZES = [100, 300, 1000, 3000, 20000, 100000]


def fit_readout(X, Y, Xva, Yva, Xte, Yte, n, seed=0):
    net = MLP([X.shape[1], 256, 256, Y.shape[1]], layernorm=True, rng=np.random.default_rng(seed))
    steps = int(np.clip(30 * np.sqrt(n), 800, 4000))
    cfg = TrainConfig(steps=steps, lr=1e-3, batch_size=min(256, n), eval_every=max(steps // 8, 50), weight_decay=1e-4,
                      optimizer="adamw", seed=seed)

    def loss_fn(idx):
        return F.mse_loss(net(Tensor(X[idx])), Tensor(Y[idx]))

    def eval_fn():
        with no_grad():
            p = net(Tensor(Xva)).data
        return float(np.sum((p - Yva) ** 2) / np.sum(Yva ** 2))

    train_loop(net.parameters(), loss_fn, n, cfg, eval_fn)
    with no_grad():
        p = net(Tensor(Xte)).data
    return float(np.sum((p - Yte) ** 2) / np.sum(Yte ** 2)), p


if __name__ == "__main__":
    world, data, links, codes, bank = load_system("star5")
    base = {n: {s: bank.get(n, s) for s in ("train", "val", "test")} for n in OBSERVED}
    Y = {s: bank.get(TARGET, s) for s in ("train", "val", "test")}
    rows, hstats = [], {}
    perm = np.random.default_rng(1).permutation(len(Y["train"]))
    for topo, max_order in (("chain", 3), ("ring", 3), ("complete", 3)):
        levels = interlink_hierarchy(OBSERVED, max_order, topology=topo, max_nodes=24, rng=np.random.default_rng(0))
        t0 = time.time()
        H = InterlinkHierarchyModel(levels, d_code=16, hidden=128, seed=0)
        stats = H.fit(base, TrainConfig(steps=1500, lr=2e-3, batch_size=256, eval_every=750, warmup=50))
        hstats[topo] = {"nodes_per_order": [len(l.names) for l in levels], "fit_seconds": time.time() - t0,
                        "recon_by_order": {int(o): float(np.mean([v["recon_nmse_test"] for v in stats.values() if v["order"] == o]))
                                           for o in sorted({v["order"] for v in stats.values()})}}
        for order in range(len(levels)):
            Xs = {s: H.features(s, order) for s in ("train", "val", "test")}
            for n in SAMPLE_SIZES:
                idx = perm[:n]
                lat, pred = fit_readout(Xs["train"][idx], Y["train"][idx], Xs["val"], Y["val"], Xs["test"], Y["test"], n)
                dat = data.nmse(TARGET, links[TARGET].decode_array(bank.raw(TARGET, pred)), "test") if n in (1000, 100000) else None
                rows.append({"topology": topo, "order": order, "n_labelled": n, "feature_dim": int(Xs["train"].shape[1]),
                             "interlink_nodes": H.count(order) - len(OBSERVED), "latent_nmse_test": lat, "data_nmse_test": dat})
                log(f"{topo:8s} order {order} n={n:6d} latent NMSE {lat:.4f}")

    growth = {n: regular_line_graph_sequence(n, 6) for n in range(2, 8)}
    verified = {n: verify_line_graph_sequence(n, 3) for n in range(2, 6)}

    fig, axes = plots.plt.subplots(1, 3, figsize=(16, 4.3))
    for k, topo in enumerate(("chain", "ring", "complete")):
        ax = axes[k]
        for order in sorted({r["order"] for r in rows if r["topology"] == topo}):
            rr = [r for r in rows if r["topology"] == topo and r["order"] == order]
            ax.plot([r["n_labelled"] for r in rr], [r["latent_nmse_test"] for r in rr], marker="o",
                    label=f"orders ≤ {order} ({rr[0]['interlink_nodes']} interlink nodes)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("target-labelled samples")
        ax.set_ylabel("test NMSE of D1 code")
        ax.set_title(f"E06 · {topo} interlinking")
        ax.legend(fontsize=7)
    plots.save(fig, fig_path("e06_orders_fewshot"))

    fig, axes = plots.plt.subplots(1, 2, figsize=(12, 4.2))
    for n, seq in growth.items():
        axes[0].plot([s["order"] for s in seq], [max(s["vertices"], 0.8) for s in seq], marker="o", label=f"CBG of order {n}")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("interlink order k (vertex–edge swaps)")
    axes[0].set_ylabel("|V(L^k(K_n))|")
    axes[0].set_title("Interlink nodes created by repeated vertex–edge swap")
    axes[0].legend(fontsize=7)
    for topo, st in hstats.items():
        axes[1].plot(list(st["recon_by_order"].keys()), list(st["recon_by_order"].values()), marker="o", label=topo)
    axes[1].set_xlabel("interlink order")
    axes[1].set_ylabel("Y-split reconstruction NMSE of parents")
    axes[1].set_title("Information retained by interlink nodes")
    axes[1].legend()
    plots.save(fig, fig_path("e06_growth"))

    save_result("e06_orders", {"rows": rows, "hierarchies": hstats, "line_graph_growth": growth,
                               "explicit_construction_verified": verified})
    log("done")
