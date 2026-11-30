"""E09 — The Cross-DL RING, cross-backpropagation on △(A, B, C), ring merging.

A. Ring D1 → D2 → D3 → D4 → D5 → D1 (bidirectional): schedules joint / Clock /
   StarShock / circular back-propagation with equal per-link budgets; two-way
   inference (clockwise, counter-clockwise, combined) for every pair.
B. Triangle (D1, D2, D5): cycle, split (X ↦ [Y:Z], Y ↔ Z), joint, circular and
   the mean-pooled solutions.
C. Ring merging on the 32-node reality: two 6-node rings, pre-trained by
   "roaming", then merged by a shared node (figure eight), bridges or complete
   inter-ring links ("merge every ring and lay interlinks between rings").
"""
import sys

import numpy as np

from common import fig_path, load_result, load_system, log, save_result

from creation.crossdl import CrossDLRing, GraphLinkSystem, run_triangle, train_all_links
from creation.graph import merge_rings, ring_graph
from creation.viz import plots


def code_dict(bank, names, n_raw=None):
    return {n: {s: bank.get(n, s) for s in ("train", "val", "test")} for n in names}


def run_ring_and_triangle(out):
    world, data, links, codes, bank = load_system("star5")
    names = world.spec.names
    cd = code_dict(bank, names)

    # ------------------------------------------------------------- A. ring
    sched_curves, sched_final, ring_pairs = {}, {}, {}
    for sched in ("joint", "clock", "starshock", "circular"):
        ring = CrossDLRing(names, cd, hidden=128, seed=3)
        hist = ring.train(sched, steps=1200, batch=256, loops_M=4, eval_every=60)
        errs = ring.link_errors("test")
        sched_curves[sched] = hist
        sched_final[sched] = {"mean_link_nmse": float(np.mean(list(errs.values()))),
                              "links": {f"{u}->{v}": e for (u, v), e in errs.items()}}
        pairs = {}
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i != j:
                    pairs[f"{a}->{b}"] = ring.two_way(a, b)
        ring_pairs[sched] = pairs
        log(f"ring {sched}: mean link NMSE {sched_final[sched]['mean_link_nmse']:.4f}")
    out["ring"] = {"final": sched_final, "pairs": ring_pairs,
                   "curves": {k: {kk: v[kk] for kk in ("updates", "mean_link_nmse")} for k, v in sched_curves.items()}}

    # --------------------------------------------------------- B. triangle
    tri = run_triangle({"A": cd["D1"], "B": cd["D2"], "C": cd["D5"]}, ("A", "B", "C"), steps=1500, hidden=128, seed=4)
    out["triangle"] = tri
    log(f"triangle means: {tri['means']}")
    figure_ring_triangle(sched_curves, sched_final, ring_pairs, tri)


def run_merging(out):
    # ------------------------------------------------------- C. ring merging
    # two 6-node rings of the hierarchical 32-node reality: ring A holds clusters 0–1, ring B clusters 2–3; nodes of
    # different rings share their quad-level and global latent groups, so information can flow between the rings
    w32, d32, l32, c32, b32 = load_system("cluster32")
    ra = ["C0N0", "C0N1", "C0N2", "C0N3", "C1N0", "C1N1"]
    rb = ["C2N0", "C2N1", "C2N2", "C2N3", "C3N0", "C3N1"]
    rb8 = ["C1N1", "C2N1", "C2N2", "C2N3", "C3N0", "C3N1"]  # shares C1N1 with ring A (figure eight)
    cd32 = code_dict(b32, sorted(set(ra + rb + rb8)))
    src_eval, dst_eval = ra[:4], ["C2N1", "C2N2", "C2N3", "C3N0"]
    floors = {(a, b): w32.subset_floor(b, [a], n=1024)["floor"] for a in src_eval for b in dst_eval}
    from creation.graph import Graph
    direct = GraphLinkSystem(Graph(src_eval + dst_eval, [(a, b) for a in src_eval for b in dst_eval]), cd32, hidden=128, seed=9)
    train_all_links(direct, 800)

    def data_err(b, pred_code):
        """Data-space NMSE of a code-space prediction (decoded by the target's intralink) — comparable to the floor."""
        return float(d32.nmse(b, l32[b].decode_array(b32.raw(b, pred_code.astype(np.float32))), "test"))

    direct_err = {(a, b): data_err(b, direct.apply(a, b, cd32[a]["test"])) for a in src_eval for b in dst_eval}
    merges = {"direct links (reference)": {"cross_ring_reachable": True, "new_links": len(direct_err),
                                           "mean_cross_ring_nmse": float(np.mean(list(direct_err.values()))),
                                           "mean_gap_to_floor": float(np.mean([direct_err[k] - floors[k] for k in floors])),
                                           "mean_hops": 1.0}}
    log(f"direct cross-ring links: data NMSE {merges['direct links (reference)']['mean_cross_ring_nmse']:.4f} "
        f"(mean floor {np.mean(list(floors.values())):.4f})")
    for mode, graph in (("separate", None), ("bridge-1", merge_rings(ring_graph(ra), ring_graph(rb), "bridge", 1)),
                        ("bridge-3", merge_rings(ring_graph(ra), ring_graph(rb), "bridge", 3)),
                        ("complete", merge_rings(ring_graph(ra), ring_graph(rb), "complete")),
                        ("figure-eight", merge_rings(ring_graph(ra), ring_graph(rb8), "shared", shared=("C1N1", "C1N1")))):
        if graph is None:
            sysA = GraphLinkSystem(ring_graph(ra), cd32, hidden=128, seed=6)
            sysB = GraphLinkSystem(ring_graph(rb), cd32, hidden=128, seed=7)
            train_all_links(sysA, 800)
            train_all_links(sysB, 800)
            within = [np.mean(list(sysA.link_errors("test").values())), np.mean(list(sysB.link_errors("test").values()))]
            merges[mode] = {"cross_ring_reachable": False, "within_ring_link_nmse": float(np.mean(within)),
                            "mean_cross_ring_nmse": 1.0, "mean_hops": None}
            continue
        system = GraphLinkSystem(graph, cd32, hidden=128, seed=8)
        ring_edges = set(ring_graph(ra).edges) | set(ring_graph(rb).edges) | set(ring_graph(rb8).edges)
        old = [e for e in system.links if e in ring_edges]
        new = [e for e in system.links if e not in ring_edges]
        train_all_links(system, 800, only=old)          # roaming: pre-train every ring
        if new:
            train_all_links(system, 800, only=new)      # lay interlinks between rings
        cross, hops, gap = [], [], []
        for a in src_eval:
            for b in dst_eval:
                pred, info = system.infer(a, b, "test", mode="pool")
                e = data_err(b, pred)
                cross.append(e)
                hops.append(info["hops"])
                gap.append(e - floors[(a, b)])
        merges[mode] = {"cross_ring_reachable": True, "new_links": len(new), "mean_cross_ring_nmse": float(np.mean(cross)),
                        "mean_hops": float(np.mean(hops)), "mean_gap_to_floor": float(np.mean(gap)), "nodes": len(graph.nodes)}
        log(f"merge {mode}: cross-ring NMSE {np.mean(cross):.4f} hops {np.mean(hops):.2f} new links {len(new)}")
    out["merging"] = merges
    out["merging_floor_mean"] = float(np.mean(list(floors.values())))
    out["merging_setup"] = {"ring_A": ra, "ring_B": rb, "ring_B_figure_eight": rb8, "sources": src_eval,
                            "targets": dst_eval, "floors": {f"{a}->{b}": v for (a, b), v in floors.items()},
                            "direct": {f"{a}->{b}": v for (a, b), v in direct_err.items()}}

    figure_merging(merges, out["merging_floor_mean"])


def figure_ring_triangle(sched_curves, sched_final, ring_pairs, tri):
    fig, axes = plots.plt.subplots(1, 3, figsize=(16, 4.3))
    for k, (sched, h) in enumerate(sched_curves.items()):
        axes[0].plot(h["updates"], h["mean_link_nmse"], label=sched, color=plots.PALETTE[k])
    axes[0].set_yscale("log")
    axes[0].set_xlabel("per-link gradient updates (total)")
    axes[0].set_ylabel("mean link NMSE (val)")
    axes[0].set_title("E09 · Ring schedules: joint / Clock / StarShock / circular")
    axes[0].legend()
    sched = min(sched_final, key=lambda s: sched_final[s]["mean_link_nmse"])
    P = ring_pairs[sched]
    hopsd = {}
    for key, v in P.items():
        h = min(v["hops_cw"], v["hops_ccw"])
        hopsd.setdefault(h, {"short": [], "long": [], "both": []})
        short, long_ = (v["cw"], v["ccw"]) if v["hops_cw"] <= v["hops_ccw"] else (v["ccw"], v["cw"])
        hopsd[h]["short"].append(short)
        hopsd[h]["long"].append(long_)
        hopsd[h]["both"].append(v["both"])
    hs = sorted(hopsd)
    for k, lab in enumerate(("short", "long", "both")):
        axes[1].plot(hs, [np.mean(hopsd[h][lab]) for h in hs], marker="o", label={"short": "shorter arc", "long": "longer arc",
                                                                                   "both": "both arcs combined"}[lab])
    axes[1].set_xlabel("ring distance (hops of the shorter arc)")
    axes[1].set_ylabel("test NMSE")
    axes[1].set_title(f"Two-way inference around the ring ({sched})")
    axes[1].legend()
    tm = tri["means"]
    plots.bars(axes[2], list(tm.keys()), list(tm.values()), title="△(D1, D2, D5): cross-backpropagation solutions",
               ylabel="mean pair NMSE (test)")
    plots.save(fig, fig_path("e09_ring_triangle"))


def figure_merging(merges, floor_mean):
    fig, ax = plots.plt.subplots(figsize=(9, 3.8))
    mm = merges
    plots.bars(ax, list(mm.keys()), [v["mean_cross_ring_nmse"] for v in mm.values()],
               title="E09 · Merging two pre-trained 6-node rings: cross-ring inference (cluster reality)",
               ylabel="data-space test NMSE", hline=floor_mean, hline_label="mean Bayes floor")
    for i, v in enumerate(mm.values()):
        if v.get("mean_hops"):
            ax.text(i, v["mean_cross_ring_nmse"] * 0.5, f"{v['mean_hops']:.1f} hops", ha="center", fontsize=7, color="white")
    plots.save(fig, fig_path("e09_ring_merging"))


if __name__ == "__main__":
    parts = set(sys.argv[1:]) or {"A", "B", "C"}   # e.g. `python e09_crossdl.py C` reruns the ring merging only
    out = {} if parts >= {"A", "B", "C"} else load_result("e09_crossdl")
    if parts & {"A", "B"}:
        run_ring_and_triangle(out)
    if "C" in parts:
        run_merging(out)
    save_result("e09_crossdl", out)
    log("done")
