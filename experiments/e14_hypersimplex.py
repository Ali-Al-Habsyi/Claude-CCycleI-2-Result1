"""E14 — HypersimplecticDRL over permutative integration configurations.

"Permutative Integration gives various avenues of inference of D_T, so vary
avenue of inference by traversal over permutative integration configurations.
This would give a hypersimplectic agent."  The K avenues are the trained
integrations D_T ← S of E04 (|S| ≥ 2); the state is a point on the scaled
hypersimplex of mixing weights; actions expand / shrink / fluctuate it; the
reward is the validation loss reduction.  Compared with the convex stacking
optimum, uniform mixing and the best single avenue.
"""
import os

import numpy as np

from common import ARTIFACTS, audit_module, fig_path, load_result, load_system, log, save_result, snapshot

from creation.analysis import summarize_audit
from creation.drl import PPO, HypersimplexEnv, stacking_oracle
from creation.viz import plots

if __name__ == "__main__":
    world, data, links, codes, bank = load_system("star5")
    table = load_result("e04_combinatorics")["table"]
    preds = np.load(os.path.join(ARTIFACTS, "e04_predictions.npz"))
    rows, audits = [], []
    for t in world.spec.names:
        keys = [r["key"] for r in table if r["target"] == t and r["size"] >= 2]
        Pv = np.stack([preds[f"{k}__val"] for k in keys])
        Pt = np.stack([preds[f"{k}__test"] for k in keys])
        Yv, Yt = bank.get(t, "val"), bank.get(t, "test")
        nm = lambda P, Y: float(np.sum((P - Y) ** 2) / np.sum(Y ** 2))  # noqa: E731
        single_val = np.array([nm(P, Yv) for P in Pv])
        best = int(np.argmin(single_val))
        oracle = stacking_oracle(Pv, Yv)

        def mk(i, Pv=Pv, Yv=Yv):
            return HypersimplexEnv(Pv, Yv, L=1.0, step=0.15, max_steps=30, seed=i, allow_stop=False)

        env = mk(0)
        ppo = PPO(env.obs_dim, env.n_actions, lr=1e-3, seed=1, gamma=0.99, entropy=0.003)
        init = snapshot(ppo.net)
        # model selection on the validation loss (the reward signal itself); the test split stays held out
        hist = ppo.train(mk, 150, n_envs=8, steps_per_env=30, eval_fn=lambda a: a.greedy_rollout(mk(0))["info"]["loss"],
                         eval_every=5, keep_best=True, maximize=False)
        audits.extend(audit_module(f"ppo-hypersimplex:{t}", ppo.net, init))
        roll = ppo.greedy_rollout(mk(0))
        w_agent = roll["info"]["weights"]
        mix = lambda w, P: np.tensordot(w, P, axes=1)  # noqa: E731
        res = {
            "target": t, "K": len(keys), "avenues": keys,
            "best_single": {"key": keys[best], "val": float(single_val[best]), "test": nm(Pt[best], Yt)},
            "uniform": {"val": nm(Pv.mean(0), Yv), "test": nm(Pt.mean(0), Yt)},
            "oracle_stacking": {"val": oracle["loss"], "test": nm(mix(oracle["weights"], Pt), Yt), "weights": oracle["weights"]},
            "hypersimplectic_drl": {"val": roll["info"]["loss"], "test": nm(mix(w_agent, Pt), Yt), "weights": w_agent,
                                    "curve": hist["eval"], "curve_iterations": hist["iteration"], "actions": roll["actions"],
                                    "best_iteration": hist.get("best_iteration"), "last_iteration_val": hist["eval"][-1]},
        }
        res["data_space_test"] = {
            "best_single": data.nmse(t, links[t].decode_array(bank.raw(t, Pt[best])), "test"),
            "hypersimplectic_drl": data.nmse(t, links[t].decode_array(bank.raw(t, mix(w_agent, Pt).astype(np.float32))), "test"),
            "oracle_stacking": data.nmse(t, links[t].decode_array(bank.raw(t, mix(oracle["weights"], Pt).astype(np.float32))), "test"),
        }
        rows.append(res)
        log(f"{t}: best single {res['best_single']['test']:.4f}  uniform {res['uniform']['test']:.4f}  "
            f"agent {res['hypersimplectic_drl']['test']:.4f}  oracle {res['oracle_stacking']['test']:.4f}")

    fig, axes = plots.plt.subplots(1, 3, figsize=(19, 4.2))
    labels = ["best single", "uniform", "hypersimplectic DRL", "oracle stacking"]
    keys = ["best_single", "uniform", "hypersimplectic_drl", "oracle_stacking"]
    xs = np.arange(len(rows))
    for k, (lab, key) in enumerate(zip(labels, keys)):
        axes[0].bar(xs + (k - 1.5) * 0.2, [r[key]["test"] for r in rows], width=0.2, label=lab, color=plots.PALETTE[k])
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([r["target"] for r in rows])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("test NMSE (code space)")
    axes[0].set_title("E14 · Mixing inference avenues on the hypersimplex")
    axes[0].legend(fontsize=7)
    r0 = rows[0]
    axes[1].bar(range(r0["K"]), r0["hypersimplectic_drl"]["weights"], width=0.4, label="agent", color=plots.PALETTE[2])
    axes[1].bar(np.arange(r0["K"]) + 0.4, r0["oracle_stacking"]["weights"], width=0.4, label="oracle", color=plots.PALETTE[3])
    axes[1].set_xticks(np.arange(r0["K"]) + 0.2)
    axes[1].set_xticklabels([k.split("<-")[1] for k in r0["avenues"]], rotation=60, ha="right", fontsize=7)
    axes[1].set_ylabel("weight on the simplex")
    axes[1].set_title(f"Learned hypersimplex point for {r0['target']}")
    axes[1].legend()
    for k, r in enumerate(rows):
        h = r["hypersimplectic_drl"]
        rel = np.array(h["curve"]) / r["best_single"]["val"]
        axes[2].plot(h["curve_iterations"], rel, color=plots.PALETTE[k], label=r["target"], marker="o", ms=2)
        axes[2].scatter([h["best_iteration"]], [h["val"] / r["best_single"]["val"]], color=plots.PALETTE[k], marker="*", s=80)
    axes[2].axhline(1.0, color="k", ls=":", lw=0.8, label="best single avenue")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("PPO iteration")
    axes[2].set_ylabel("greedy-rollout val loss / best single")
    axes[2].set_title("Learning curves (★ selected checkpoint)")
    axes[2].legend(fontsize=7)
    plots.save(fig, fig_path("e14_hypersimplex"))
    save_result("e14_hypersimplex", {"rows": rows, "audit_summary": summarize_audit(audits), "audit": audits})
    log("done")
