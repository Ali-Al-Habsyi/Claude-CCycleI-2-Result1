"""E15 — Optimal Online Exploration (OOE) and CompletionExpansionDRL.

"{D_i} found through Optimal Online Exploration with losses L_i = loss(D_T, D_i)
… An additional RL-agent might expand the ClusterSystem by searching for
data-nodes that give the optimal improvement."

A. Population study over *all 32 targets* of the 32-node reality.  For each
   target the pool holds the other 31 nodes; with budgets k = 2, 3 the study
   compares naive OOE (the k best single-node losses), greedy marginal
   expansion, random sets and the exhaustive oracle (465 / 4 495 subsets per
   target).  How often is naive OOE suboptimal, by how much, and why?
B. Detail for D1 and the targets where naive OOE fails worst: budgets 2–4,
   a UCB online explorer with noisy probes, a PPO CompletionExpansionDRL agent
   and exhaustive oracles (31 465 subsets for k = 4).

All subset losses come from one random-feature ridge probe on order-0 codes
whose Gram blocks are computed once, so every subset costs a single small
linear solve.
"""
import itertools
import time

import numpy as np

from common import audit_module, fig_path, load_system, log, save_result, snapshot

from creation.analysis import summarize_audit
from creation.drl import PPO, ExpansionEnv
from creation.viz import plots

POP_BUDGETS = (2, 3)
DETAIL_BUDGETS = (2, 3, 4)
TOL = 0.005  # a selection is "optimal" when its validation loss is within TOL of the exhaustive optimum


class GramProbe:
    """Random-feature ridge regression on order-0 codes, solved from cached Gram blocks.

    Node p gets the features F_p = [h_p, tanh(h_p W_p)] (W_p random, fixed).  The
    Gram matrix Φᵀ Φ of all features of all nodes and the cross moments Φᵀ Y with
    every node's code are accumulated once per split; the ridge fit of any subset
    S → T and its validation / test loss then follow from sub-blocks:

        β = (Φ_Sᵀ Φ_S + λ n I)⁻¹ Φ_Sᵀ Y_T,   SSE = tr(βᵀ G_S β) − 2 tr(βᵀ C_ST) + ‖Y_T‖².
    """

    def __init__(self, bank, names, m: int = 48, ridge: float = 1e-3, n_fit: int = 40000, seed: int = 0,
                 chunk: int = 4000):
        rng = np.random.default_rng(seed)
        self.names = list(names)
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.d = bank.dim(self.names[0])
        self.width = self.d + m
        self.ridge = ridge
        W = {p: rng.normal(size=(self.d, m)) / np.sqrt(self.d) for p in self.names}
        self.G, self.C, self.YY, self.n = {}, {}, {}, {}
        P = len(self.names) * self.width + 1
        for split in ("train", "val", "test"):
            n_rows = min(n_fit, len(bank.get(self.names[0], split))) if split == "train" else len(bank.get(self.names[0], split))
            G = np.zeros((P, P))
            C = np.zeros((P, len(self.names) * self.d))
            YY = np.zeros(len(self.names) * self.d)
            for s in range(0, n_rows, chunk):
                H = [bank.get(p, split)[s:min(s + chunk, n_rows)].astype(np.float64) for p in self.names]
                Phi = np.concatenate([np.concatenate([h, np.tanh(h @ W[p])], 1) for p, h in zip(self.names, H)]
                                     + [np.ones((len(H[0]), 1))], 1)
                Y = np.concatenate(H, 1)
                G += Phi.T @ Phi
                C += Phi.T @ Y
                YY += (Y ** 2).sum(0)
            self.G[split], self.C[split], self.YY[split], self.n[split] = G, C, YY, n_rows
        self.bias = P - 1
        self.cache = {}
        self.solves = 0

    def _cols(self, S):
        return np.concatenate([np.arange(self.idx[p] * self.width, (self.idx[p] + 1) * self.width) for p in S] + [[self.bias]])

    def _ycols(self, t):
        return np.arange(self.idx[t] * self.d, (self.idx[t] + 1) * self.d)

    def losses(self, t, S):
        """(validation, test) NMSE of the ridge probe S → t."""
        S = tuple(sorted(S))
        if not S:
            return 1.0, 1.0
        key = (t, S)
        if key not in self.cache:
            I, J = self._cols(S), self._ycols(t)
            A = self.G["train"][np.ix_(I, I)] + self.ridge * self.n["train"] * np.eye(len(I))
            beta = np.linalg.solve(A, self.C["train"][np.ix_(I, J)])
            self.solves += 1
            out = []
            for split in ("val", "test"):
                G, Cs, yy = self.G[split][np.ix_(I, I)], self.C[split][np.ix_(I, J)], self.YY[split][J].sum()
                sse = float(np.sum(beta * (G @ beta)) - 2 * np.sum(beta * Cs) + yy)
                out.append(sse / yy)
            self.cache[key] = tuple(out)
        return self.cache[key]

    def loss(self, t, S, split="val"):
        return self.losses(t, S)[0 if split == "val" else 1]


def coverage(world, t, S):
    tg = set(world.spec.nodes[world.node_index[t]].groups)
    cov = set()
    for p in S:
        cov |= set(world.spec.nodes[world.node_index[p]].groups)
    return len(tg & cov) / len(tg)


def select(probe, t, pool, k, single):
    """naive OOE, greedy expansion and the exhaustive oracle for budget k."""
    naive = [pool[i] for i in np.argsort(single)[:k]]
    greedy = []
    for _ in range(k):
        greedy.append(min((p for p in pool if p not in greedy), key=lambda p: probe.loss(t, greedy + [p])))
    best_S, best_L = None, np.inf
    for S in itertools.combinations(pool, k):
        L = probe.loss(t, S)
        if L < best_L:
            best_S, best_L = list(S), L
    return {"naive_ooe": naive, "greedy_expansion": greedy, "oracle": best_S}


def ucb_explore(single, pool, rng, rounds_per_arm=3, noise=0.15, c=0.3):
    """UCB over noisy single-node probes (small validation batches): returns the arm believed best."""
    counts, means = np.zeros(len(pool)), np.zeros(len(pool))
    for step in range(rounds_per_arm * len(pool)):
        i = int(np.argmax(np.where(counts == 0, np.inf, -means + c * np.sqrt(2 * np.log(step + 1) / np.maximum(counts, 1)))))
        noisy = single[i] * (1 + noise * rng.normal())
        counts[i] += 1
        means[i] += (noisy - means[i]) / counts[i]
    return pool[int(np.argmin(means))], counts


def population_figure(pop, summary):
    """Figure of the population study (also used by replot.py)."""
    fig, axes = plots.plt.subplots(1, 3, figsize=(17, 4.4))
    meths = [("naive_ooe", "naive OOE"), ("greedy_expansion", "greedy expansion"), ("random", "random set")]
    budgets = sorted(int(k[1:]) for k in summary)
    xs = np.arange(len(budgets))
    for m, (key, lab) in enumerate(meths):
        vals = [summary[f"k{k}"][key]["optimal_fraction"] for k in budgets]
        axes[0].bar(xs + (m - 1) * 0.25, vals, width=0.25, label=lab, color=plots.PALETTE[m])
        for x, v in zip(xs + (m - 1) * 0.25, vals):
            axes[0].text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([f"budget k = {k}" for k in budgets])
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel(f"fraction of the {len(pop)} targets within {TOL} of the oracle")
    axes[0].set_title("E15 · How often does each selection rule find the optimum?")
    axes[0].legend(fontsize=7)
    for m, (key, lab) in enumerate(meths[:2]):
        reg = np.sort([r[f"k3_{key}"]["regret"] for r in pop])[::-1]
        axes[1].plot(np.arange(1, len(reg) + 1), np.maximum(reg, 1e-5), marker="o", ms=3, label=lab, color=plots.PALETTE[m])
    axes[1].axhline(TOL, color="k", ls=":", lw=0.8, label="tolerance")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("targets ranked by regret (values < 1e-5 drawn at 1e-5)")
    axes[1].set_ylabel("validation regret vs exhaustive oracle (k = 3)")
    axes[1].set_title(f"Regret profile over the {len(pop)} targets")
    axes[1].legend(fontsize=7)
    rng = np.random.default_rng(0)
    cov_gap = np.array([r["k3_oracle"]["coverage"] - r["k3_naive_ooe"]["coverage"] for r in pop])
    reg_n = np.array([max(r["k3_naive_ooe"]["regret"], 1e-5) for r in pop])
    jit = cov_gap + rng.uniform(-0.025, 0.025, size=len(pop))
    fail = reg_n > TOL
    axes[2].scatter(jit[fail], reg_n[fail], color=plots.PALETTE[0], s=24, label="naive OOE suboptimal")
    axes[2].scatter(jit[~fail], reg_n[~fail], color=plots.PALETTE[2], s=24, label="naive OOE optimal")
    axes[2].axhline(TOL, color="k", ls=":", lw=0.8)
    axes[2].set_yscale("log")
    axes[2].set_xticks(sorted(set(np.round(cov_gap, 2))))
    axes[2].set_xlabel("target groups covered: oracle − naive (k = 3, jittered)")
    axes[2].set_ylabel("naive OOE regret")
    axes[2].set_title("Naive failures come from redundant picks")
    axes[2].legend(fontsize=7, loc="center right")
    plots.save(fig, fig_path("e15_population"))


if __name__ == "__main__":
    world, data, links, codes, bank = load_system("random32")
    names = world.spec.names
    t0 = time.time()
    probe = GramProbe(bank, names)
    log(f"Gram probe ready ({time.time() - t0:.0f}s): {probe.G['train'].shape[0]} features")

    # ------------------------------------------------------------- A. population
    pop = []
    t0 = time.time()
    for t in names:
        pool = [n for n in names if n != t]
        single = np.array([probe.loss(t, (p,)) for p in pool])
        rec = {"target": t, "n_informative": int(np.sum(single < 0.98)), "best_single": float(single.min()),
               "target_groups": len(world.spec.nodes[world.node_index[t]].groups)}
        rng = np.random.default_rng(len(pop))
        for k in POP_BUDGETS:
            sel = select(probe, t, pool, k, single)
            opt = probe.loss(t, sel["oracle"])
            for m, S in sel.items():
                v, te = probe.losses(t, S)
                rec[f"k{k}_{m}"] = {"set": S, "val": v, "test": te, "regret": v - opt, "optimal": bool(v - opt <= TOL),
                                    "coverage": coverage(world, t, S)}
            rnd = [list(rng.choice(pool, size=k, replace=False)) for _ in range(50)]
            rv = np.array([probe.loss(t, S) for S in rnd])
            rec[f"k{k}_random"] = {"val": float(rv.mean()), "regret": float(rv.mean() - opt),
                                   "optimal": float(np.mean(rv - opt <= TOL))}
            # redundancy diagnosis: do the naive picks cover fewer target groups than the oracle?
            rec[f"k{k}_naive_redundant"] = bool(rec[f"k{k}_naive_ooe"]["coverage"] < rec[f"k{k}_oracle"]["coverage"] - 1e-9)
        pop.append(rec)
        log(f"{t}: k=2 naive {rec['k2_naive_ooe']['regret']:+.4f} greedy {rec['k2_greedy_expansion']['regret']:+.4f} | "
            f"k=3 naive {rec['k3_naive_ooe']['regret']:+.4f} greedy {rec['k3_greedy_expansion']['regret']:+.4f} "
            f"({probe.solves} solves, {time.time() - t0:.0f}s)")

    summary = {}
    for k in POP_BUDGETS:
        s = {}
        for m in ("naive_ooe", "greedy_expansion", "random"):
            reg = np.array([r[f"k{k}_{m}"]["regret"] for r in pop])
            opt = np.array([float(r[f"k{k}_{m}"]["optimal"]) for r in pop])
            s[m] = {"mean_regret": float(reg.mean()), "max_regret": float(reg.max()), "optimal_fraction": float(opt.mean()),
                    "median_regret": float(np.median(reg))}
        fails = [r for r in pop if not r[f"k{k}_naive_ooe"]["optimal"]]
        s["naive_failures"] = len(fails)
        s["naive_failures_redundant"] = int(sum(r[f"k{k}_naive_redundant"] for r in fails))
        s["greedy_failures"] = int(sum(not r[f"k{k}_greedy_expansion"]["optimal"] for r in pop))
        s["oracle_coverage"] = float(np.mean([r[f"k{k}_oracle"]["coverage"] for r in pop]))
        s["naive_coverage"] = float(np.mean([r[f"k{k}_naive_ooe"]["coverage"] for r in pop]))
        s["greedy_coverage"] = float(np.mean([r[f"k{k}_greedy_expansion"]["coverage"] for r in pop]))
        summary[f"k{k}"] = s
        log(f"k={k}: naive optimal {s['naive_ooe']['optimal_fraction']:.2f} (mean regret {s['naive_ooe']['mean_regret']:.4f}), "
            f"greedy optimal {s['greedy_expansion']['optimal_fraction']:.2f}; naive failures {len(fails)}, "
            f"{s['naive_failures_redundant']} with redundant picks")

    # ------------------------------------------------------------- B. detail
    hard = sorted(pop, key=lambda r: -r["k3_naive_ooe"]["regret"])
    detail_targets = ["D1"] + [r["target"] for r in hard if r["target"] != "D1" and r["k3_naive_ooe"]["regret"] > TOL][:3]
    detail, audits = [], []
    for t in detail_targets:
        pool = [n for n in names if n != t]
        single = np.array([probe.loss(t, (p,)) for p in pool])
        Z = {p: bank.get(p, "val")[:2000] for p in pool}
        R = np.zeros((len(pool), len(pool)))
        for i, a in enumerate(pool):
            for j, b in enumerate(pool):
                if i < j:
                    C = np.corrcoef(Z[a].T, Z[b].T)[: Z[a].shape[1], Z[a].shape[1]:]
                    R[i, j] = R[j, i] = float(np.abs(C).max())
        for k in DETAIL_BUDGETS:
            res = {"target": t, "budget": k}
            t1 = time.time()
            res.update(select(probe, t, pool, k, single))
            res["oracle_seconds"] = time.time() - t1
            rng = np.random.default_rng(100 + k)
            first, counts = ucb_explore(single, pool, rng)
            cur = [first]
            for _ in range(k - 1):
                cur.append(min((p for p in pool if p not in cur), key=lambda p: probe.loss(t, cur + [p])))
            res["ucb_online"] = cur

            def mk(i, k=k, t=t, pool=pool, single=single, R=R):
                return ExpansionEnv(lambda S: probe.loss(t, [pool[j] for j in S]), single, R, np.ones(len(pool)),
                                    cost_weight=0.0, budget=k)

            env = mk(0)
            ppo = PPO(env.obs_dim, env.n_actions, lr=3e-3, seed=k, entropy=0.02)
            init = snapshot(ppo.net)
            hist = ppo.train(mk, 60, n_envs=8, steps_per_env=2 * (k + 1),
                             eval_fn=lambda a, mk=mk: -a.greedy_rollout(mk(0))["info"]["loss"], eval_every=4)
            audits.extend(audit_module(f"ppo-expansion:{t}/k{k}", ppo.net, init))
            res["completion_expansion_drl"] = [pool[j] for j in ppo.greedy_rollout(mk(0))["info"]["set"]]
            res["ppo_curve"] = [-v for v in hist["eval"]]
            res["ppo_iterations"] = hist["iteration"]
            rnd = [list(rng.choice(pool, size=k, replace=False)) for _ in range(50)]
            res["random_mean_loss"] = float(np.mean([probe.loss(t, S, "test") for S in rnd]))
            opt = probe.loss(t, res["oracle"])
            for key in ("naive_ooe", "greedy_expansion", "ucb_online", "completion_expansion_drl", "oracle"):
                S = res[key]
                res[f"{key}_val"], res[f"{key}_test"] = probe.losses(t, S)
                res[f"{key}_regret"] = res[f"{key}_val"] - opt
                res[f"{key}_coverage"] = coverage(world, t, S)
            detail.append(res)
            log(f"{t} k={k}: naive {res['naive_ooe_test']:.4f} ucb {res['ucb_online_test']:.4f} "
                f"greedy {res['greedy_expansion_test']:.4f} drl {res['completion_expansion_drl_test']:.4f} "
                f"oracle {res['oracle_test']:.4f} ({res['oracle_seconds']:.1f}s oracle)")

    # ------------------------------------------------------------- figures
    population_figure(pop, summary)

    fig, axes = plots.plt.subplots(1, 2, figsize=(15, 4.4))
    methods = ["naive_ooe", "ucb_online", "greedy_expansion", "completion_expansion_drl", "oracle"]
    labels = [f"{d['target']}·k{d['budget']}" for d in detail]
    xs = np.arange(len(detail))
    for m, meth in enumerate(methods):
        axes[0].bar(xs + (m - 2) * 0.16, [d[f"{meth}_test"] for d in detail], width=0.16, label=meth.replace("_", " "),
                    color=plots.PALETTE[m])
    axes[0].plot(xs, [d["random_mean_loss"] for d in detail], "k--", marker="x", lw=0.8, label="random (mean of 50)")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("test NMSE of the target (code space)")
    axes[0].set_title("E15 · OOE vs CompletionExpansionDRL (31-node pools)")
    axes[0].legend(fontsize=7, ncol=2)
    for m, d in enumerate([d for d in detail if d["budget"] == 3]):
        axes[1].plot(d["ppo_iterations"], d["ppo_curve"], marker="o", ms=3, color=plots.PALETTE[m], label=f"{d['target']} PPO")
        axes[1].axhline(d["oracle_val"], color=plots.PALETTE[m], ls=":", lw=0.8)
    axes[1].set_xlabel("PPO iteration")
    axes[1].set_ylabel("greedy-rollout validation loss (k = 3)")
    axes[1].set_yscale("log")
    axes[1].set_title("CompletionExpansionDRL learning curves (dotted: oracle)")
    axes[1].legend(fontsize=7)
    plots.save(fig, fig_path("e15_ooe"))
    save_result("e15_ooe", {"population": pop, "summary": summary, "detail": detail, "tolerance": TOL,
                            "audit_summary": summarize_audit(audits), "audit": audits,
                            "probe": {"features": int(probe.G["train"].shape[0]), "solves": probe.solves,
                                      "n_fit": probe.n["train"]}})
    log("done")
