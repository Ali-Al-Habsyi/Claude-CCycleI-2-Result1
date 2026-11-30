"""E13 — WalkerDRL / NavigatorDRL and Algorithms 1–3.

The agent hops over data nodes and integrates them to infer D_T; the reward
is the loss reduction r̃_i = L_{s_{i−1}} − L_{s_i} minus the node's acquisition
cost (validation NMSE of the trained integration models of E04).  Agents:
PPO (actor π_A + critic π_C), REINFORCE, Q-learning, SARSA(λ), Monte-Carlo
exploring starts and the myopic greedy policy, against the exact optimum.
Algorithm 3: a UCB configuror chooses the loss-configuration of the
navigator.  Algorithms 1–2: Environment Learning (exploring starts) →
Navigation Learning (PPO) → Generation (test NMSE of the chosen integration).
A 12-node instance (2^11 subsets) uses the amortised masked fusion.
"""
import numpy as np

from common import audit_module, fig_path, load_result, load_system, log, save_result, snapshot

from creation.analysis import summarize_audit
from creation.drl import (LOSS_CONFIGS, PPO, MonteCarloES, QLearning, Reinforce, SarsaLambda, StarTraversalEnv,
                          UCBConfigurator, exact_optimum, greedy_policy)
from creation.optim import TrainConfig
from creation.star import DLStarSystem
from creation.viz import plots

COST_WEIGHTS = [0.0, 0.01, 0.03, 0.06, 0.12]
TOL = 0.002  # validation NMSE differences below this are not distinguishable (near-ties count as optimal)


def make_loss(table, target, others):
    by = {tuple(r["subset"]): r for r in table if r["target"] == target}

    def loss(S):
        if not S:
            return 1.0
        key = tuple(sorted([others[i] for i in S], key=lambda n: int(n[1:])))
        return by[key]["data_nmse_val"]
    return loss


AUDITS = []


def run_agents(make_env, seed=0, tag=""):
    env = make_env(0)
    res = {"optimum": exact_optimum(env), "greedy": greedy_policy(make_env(0))}
    ppo = PPO(env.obs_dim, env.n_actions, lr=3e-3, seed=seed)
    init = snapshot(ppo.net)
    hist = ppo.train(make_env, 100, n_envs=8, steps_per_env=24, eval_fn=lambda a: a.greedy_rollout(make_env(0))["return"],
                     eval_every=10)
    AUDITS.extend(audit_module(f"ppo-navigator:{tag}", ppo.net, init))
    g = ppo.greedy_rollout(make_env(0))
    res["ppo"] = {"return": g["return"], "set": g["info"].get("set"), "curve": hist["eval"]}
    rf = Reinforce(env.obs_dim, env.n_actions, lr=3e-3, seed=seed)
    init = snapshot(rf.net)
    hist_r = rf.train(make_env, 150, episodes_per_iter=12, eval_fn=lambda a: a.greedy_rollout(make_env(0))["return"],
                      eval_every=15)
    AUDITS.extend(audit_module(f"reinforce-navigator:{tag}", rf.net, init))
    g = rf.greedy_rollout(make_env(0))
    res["reinforce"] = {"return": g["return"], "set": g["info"].get("set"), "curve": hist_r["eval"]}
    for name, cls in (("q_learning", QLearning), ("sarsa_lambda", SarsaLambda), ("mc_exploring_starts", MonteCarloES)):
        ag = cls(make_env(0), seed=seed)
        curve = ag.train(1500, eval_every=150)
        res[name] = {**ag.greedy_return(), "curve": curve}
    return res


if __name__ == "__main__":
    world, data, links, codes, bank = load_system("star5")
    names = world.spec.names
    table = load_result("e04_combinatorics")["table"]
    test_by = {(r["target"], tuple(r["subset"])): r["data_nmse_test"] for r in table}
    rows = []
    for t in names:
        others = [m for m in names if m != t]
        costs = [world.spec.nodes[world.node_index[o]].cost for o in others]
        loss = make_loss(table, t, others)
        for w in COST_WEIGHTS:
            mk = lambda i, w=w, loss=loss, costs=costs: StarTraversalEnv(loss, 4, costs, cost_weight=w)  # noqa: E731
            res = run_agents(mk, seed=names.index(t), tag=f"{t}/w{w}")
            opt = res["optimum"]["value"]
            row = {"target": t, "cost_weight": w, "optimum": opt, "optimal_set": [others[i] for i in res["optimum"]["set"]]}
            for agent in ("greedy", "ppo", "reinforce", "q_learning", "sarsa_lambda", "mc_exploring_starts"):
                row[agent] = res[agent]["return"]
                row[f"{agent}_set"] = [others[i] for i in (res[agent]["set"] or ())]
                row[f"{agent}_regret"] = float(opt - res[agent]["return"])
                row[f"{agent}_optimal"] = bool(opt - res[agent]["return"] <= TOL)
            row["ppo_curve"] = res["ppo"]["curve"]
            row["hard"] = bool(res["greedy"]["return"] < opt - TOL)
            rows.append(row)
            log(f"{t} w={w}: optimum {opt:.4f} ppo {row['ppo']:.4f} greedy {row['greedy']:.4f} sets {row['optimal_set']}")

    # Algorithm 3: configuror over loss-configurations (judged by the true objective of the chosen set)
    t = "D1"
    others = [m for m in names if m != t]
    costs = [world.spec.nodes[world.node_index[o]].cost for o in others]
    loss = make_loss(table, t, others)
    w = 0.06
    true_env = StarTraversalEnv(loss, 4, costs, cost_weight=w)

    def evaluate_config(cfg):
        mk = lambda i: StarTraversalEnv(loss, 4, costs, cost_weight=w, loss_config=cfg["loss_config"])  # noqa: E731
        ppo = PPO(true_env.obs_dim, true_env.n_actions, lr=3e-3, seed=cfg.get("seed", 0))
        ppo.train(mk, 20, n_envs=8, steps_per_env=24, eval_every=20)
        S = ppo.greedy_rollout(mk(0))["info"].get("set", ())
        return true_env.objective(frozenset(S))

    ucb = UCBConfigurator([{"loss_config": c} for c in LOSS_CONFIGS], c=0.3)
    conf = ucb.run(evaluate_config, 16)

    # Algorithms 1–2: Environment Learning (exploring starts) → Navigation Learning (PPO) → Generation
    def features(S):
        x = np.zeros(4 + 6)
        for i in S:
            x[i] = 1.0
        for k, (i, j) in enumerate([(i, j) for i in range(4) for j in range(i + 1, 4)]):
            x[4 + k] = float(i in S and j in S)
        return np.concatenate([x, [1.0]])

    generation = []
    for budget in (4, 6, 8, 12):
        rng = np.random.default_rng(budget)
        seen = {frozenset(): 1.0}
        for _ in range(budget):  # exploring starts: random start state and random first action
            k0 = int(rng.integers(0, 4))
            S0 = frozenset(rng.choice(4, size=k0, replace=False).tolist())
            a0 = int(rng.choice([a for a in range(4) if a not in S0])) if k0 < 4 else None
            seen[S0] = true_env.L(S0)
            if a0 is not None:
                seen[S0 | {a0}] = true_env.L(S0 | {a0})
        Xf = np.array([features(S) for S in seen])
        yf = np.array(list(seen.values()))
        coef = np.linalg.solve(Xf.T @ Xf + 1e-2 * np.eye(Xf.shape[1]), Xf.T @ yf)
        L_hat = lambda S, seen=seen, coef=coef: seen.get(frozenset(S), float(np.clip(features(S) @ coef, 0.0, 1.0)))  # noqa: E731
        learned = lambda i, L_hat=L_hat: StarTraversalEnv(L_hat, 4, costs, cost_weight=w)  # noqa: E731
        ppo = PPO(true_env.obs_dim, true_env.n_actions, lr=3e-3, seed=budget)
        ppo.train(learned, 30, n_envs=8, steps_per_env=24, eval_every=30)
        S = ppo.greedy_rollout(learned(0))["info"].get("set", ())
        chosen = tuple(sorted([others[i] for i in S], key=lambda n: int(n[1:])))
        generation.append({"exploring_starts": budget, "subsets_observed": len(seen), "chosen_subset": list(chosen),
                           "objective": true_env.objective(frozenset(S)), "optimum": exact_optimum(true_env)["value"],
                           "generation_test_nmse": test_by.get((t, chosen))})
        log(f"Algorithm 1 with {budget} exploring starts: chose {chosen}, objective {generation[-1]['objective']:.4f}")

    # 12-node instance with the amortised masked fusion (2^11 subsets)
    w32, d32, l32, c32, b32 = load_system("random32")
    star = DLStarSystem(d32, l32, b32, hidden=256)
    tg = set(w32.spec.nodes[0].groups)
    informative = [n.name for n in w32.spec.nodes[1:] if set(n.groups) & tg]
    distractors = [n.name for n in w32.spec.nodes[1:] if not set(n.groups) & tg]
    pick = np.random.default_rng(12).choice(distractors, size=11 - len(informative), replace=False).tolist()
    srcs = sorted(informative + pick, key=lambda n: int(n[1:]))
    fusion, srcs, _h = star.train_masked_fusion("D1", srcs, TrainConfig(steps=5000, lr=1e-3, batch_size=256, eval_every=1000))
    cache = {}

    def big_loss(S):
        if not S:
            return 1.0
        key = frozenset(S)
        if key not in cache:
            cache[key] = star.evaluate_masked(fusion, srcs, "D1", [srcs[i] for i in S], "val", decode=False)["latent_nmse"]
        return cache[key]

    big_costs = [w32.spec.nodes[w32.node_index[s]].cost for s in srcs]
    big_rows = []
    for w in (0.01, 0.03):
        mk = lambda i, w=w: StarTraversalEnv(big_loss, len(srcs), big_costs, cost_weight=w, max_steps=5)  # noqa: E731
        env = mk(0)
        optimum = exact_optimum(env)
        greedy = greedy_policy(mk(0))
        ppo = PPO(env.obs_dim, env.n_actions, lr=3e-3, seed=1)
        hist = ppo.train(mk, 120, n_envs=8, steps_per_env=32, eval_fn=lambda a: a.greedy_rollout(mk(0))["return"], eval_every=12)
        g = ppo.greedy_rollout(mk(0))
        q = QLearning(mk(0), seed=1)
        q.train(3000, eval_every=300)
        big_rows.append({"cost_weight": w, "sources": srcs, "informative": informative,
                         "optimum": optimum["value"], "optimal_set": [srcs[i] for i in optimum["set"]],
                         "subsets_enumerated": optimum["n_subsets"], "greedy": greedy["return"], "ppo": g["return"],
                         "ppo_set": [srcs[i] for i in g["info"].get("set", ())], "q_learning": q.greedy_return()["return"],
                         "ppo_curve": hist["eval"]})
        log(f"12-node w={w}: optimum {optimum['value']:.4f} ppo {g['return']:.4f} greedy {greedy['return']:.4f}")

    # ---------------------------------------------------------------- figures
    agents = ["greedy", "ppo", "reinforce", "q_learning", "sarsa_lambda", "mc_exploring_starts"]
    ratio = {a: [r[a] / r["optimum"] if r["optimum"] > 1e-9 else 1.0 for r in rows] for a in agents}
    optimal_frac = {a: float(np.mean([r[f"{a}_optimal"] for r in rows])) for a in agents}
    hard = [r for r in rows if r["hard"]]
    hard_frac = {a: float(np.mean([r[f"{a}_optimal"] for r in hard])) if hard else None for a in agents}
    mean_regret = {a: float(np.mean([r[f"{a}_regret"] for r in rows])) for a in agents}
    fig, axes = plots.plt.subplots(1, 3, figsize=(16, 4.2))
    xs = np.arange(len(agents))
    axes[0].bar(xs - 0.2, [optimal_frac[a] for a in agents], width=0.4, label=f"all 25 tasks", color=plots.PALETTE[0])
    axes[0].bar(xs + 0.2, [hard_frac[a] or 0 for a in agents], width=0.4, label=f"{len(hard)} synergy tasks (greedy fails)",
                color=plots.PALETTE[1])
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(agents, rotation=30, ha="right")
    axes[0].set_ylabel(f"fraction optimal (regret ≤ {TOL})")
    axes[0].set_title("E13 · Navigation agents vs the exact optimum")
    axes[0].legend(fontsize=7)
    for k, t in enumerate(names):
        r = [x for x in rows if x["target"] == t and x["cost_weight"] == 0.06][0]
        axes[1].plot(np.arange(len(r["ppo_curve"])) * 10 + 10, r["ppo_curve"], label=f"{t} (opt {r['optimum']:.3f})",
                     color=plots.PALETTE[k])
        axes[1].axhline(r["optimum"], color=plots.PALETTE[k], ls=":", lw=0.8)
    axes[1].set_xlabel("PPO iteration")
    axes[1].set_ylabel("greedy-policy return")
    axes[1].set_title("PPO navigator learning curves (w = 0.06)")
    axes[1].legend(fontsize=7)
    axes[2].bar(range(len(LOSS_CONFIGS)), conf["means"], color=plots.PALETTE[:4])
    axes[2].set_xticks(range(len(LOSS_CONFIGS)))
    axes[2].set_xticklabels(LOSS_CONFIGS)
    axes[2].set_ylabel("mean objective of chosen integration")
    axes[2].set_title("Algorithm 3: UCB configuror over loss-configurations")
    plots.save(fig, fig_path("e13_walker"))
    save_result("e13_walker", {"rows": rows, "optimal_fraction": optimal_frac, "hard_task_fraction": hard_frac,
                               "hard_tasks": len(hard), "mean_regret": mean_regret, "tolerance": TOL, "configurator": conf,
                               "algorithms_1_2": generation, "twelve_node": big_rows,
                               "audit_summary": summarize_audit(AUDITS), "audit": AUDITS})
    log("done")
