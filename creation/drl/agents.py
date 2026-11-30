"""Deep reinforcement learning agents: PPO (actor-critic) and REINFORCE.

"Training may be performed by PPO or SARSA(λ) both being online reinforcement
learning algorithms" — (π_A, π_C) ← Navigation Learning: PPO.  The actor π_A
and critic π_C are MLPs; invalid actions are masked out of the categorical
policy.  Environments follow a minimal interface:

    obs, mask = env.reset();   obs, reward, done, info = env.step(a);  info["mask"]
"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

import numpy as np

from ..autodiff import Tensor, no_grad
from ..autodiff import functional as F
from ..nn import MLP, Module
from ..optim import clip_grad_norm, make_optimizer

NEG = -1e9


class ActorCritic(Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128, rng=None):
        super().__init__()
        self.actor = MLP([obs_dim, hidden, hidden, n_actions], activation="tanh", rng=rng)
        self.critic = MLP([obs_dim, hidden, hidden, 1], activation="tanh", rng=rng)
        # no output bias for the value head: the offset of the returns is carried by the tanh hidden units (a scalar
        # bias that starts at 0 is redundant and, under Adam's sign-like steps, barely leaves its start value)
        self.critic.layers[-1].bias = None
        self.n_actions = n_actions

    def logits(self, obs: np.ndarray, mask: np.ndarray):
        bias = np.where(mask, 0.0, NEG).astype(np.float32)
        return F.add(self.actor(Tensor(obs.astype(np.float32))), Tensor(bias))

    def act(self, obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator, greedy: bool = False):
        with no_grad():
            lg = self.logits(obs[None], mask[None]).data[0]
            v = float(self.critic(Tensor(obs[None].astype(np.float32))).data[0, 0])
        p = np.exp(lg - lg.max())
        p = p / p.sum()
        a = int(np.argmax(p)) if greedy else int(rng.choice(len(p), p=p))
        return a, float(np.log(p[a] + 1e-12)), v, p


def gae(rewards, values, dones, last_value, gamma, lam):
    adv = np.zeros(len(rewards))
    last = 0.0
    for t in reversed(range(len(rewards))):
        next_v = last_value if t == len(rewards) - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_v * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + np.asarray(values)


class PPO:
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128, lr: float = 3e-3, gamma: float = 1.0,
                 lam: float = 0.95, clip: float = 0.2, entropy: float = 0.01, value_coef: float = 0.5,
                 epochs: int = 4, minibatch: int = 256, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.net = ActorCritic(obs_dim, n_actions, hidden, rng=self.rng)
        self.opt = make_optimizer("adam", self.net.parameters(), lr)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.entropy, self.value_coef = entropy, value_coef
        self.epochs, self.minibatch = epochs, minibatch

    def collect(self, envs: List, steps_per_env: int):
        buf = {k: [] for k in ("obs", "mask", "act", "logp", "val", "rew", "done")}
        ep_returns, ep_infos = [], []
        for env in envs:
            obs, mask = env.reset()
            ep_ret = 0.0
            traj = {k: [] for k in buf}
            for _ in range(steps_per_env):
                a, logp, v, _p = self.net.act(obs, mask, self.rng)
                nobs, r, done, info = env.step(a)
                for k, val in zip(("obs", "mask", "act", "logp", "val", "rew", "done"), (obs, mask, a, logp, v, r, float(done))):
                    traj[k].append(val)
                ep_ret += r
                obs, mask = nobs, info["mask"]
                if done:
                    ep_returns.append(ep_ret)
                    ep_infos.append(info)
                    ep_ret = 0.0
                    obs, mask = env.reset()
            with no_grad():
                last_v = float(self.net.critic(Tensor(obs[None].astype(np.float32))).data[0, 0])
            adv, ret = gae(traj["rew"], traj["val"], traj["done"], last_v if not traj["done"][-1] else 0.0,
                           self.gamma, self.lam)
            for k in buf:
                buf[k].extend(traj[k])
            buf.setdefault("adv", []).extend(adv)
            buf.setdefault("ret", []).extend(ret)
        out = {k: np.asarray(v) for k, v in buf.items()}
        return out, ep_returns, ep_infos

    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        n = len(batch["act"])
        adv = (batch["adv"] - batch["adv"].mean()) / (batch["adv"].std() + 1e-8)
        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": []}
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, self.minibatch):
                idx = perm[start:start + self.minibatch]
                obs, mask = batch["obs"][idx], batch["mask"][idx]
                logits = self.net.logits(obs, mask)
                logp_all = F.log_softmax(logits, axis=-1)
                acts = batch["act"][idx].astype(np.int64)
                logp = logp_all[np.arange(len(idx)), acts]
                ratio = F.exp(F.sub(logp, Tensor(batch["logp"][idx].astype(np.float32))))
                a_t = Tensor(adv[idx].astype(np.float32))
                surr = F.minimum(F.mul(ratio, a_t), F.mul(F.clip(ratio, 1 - self.clip, 1 + self.clip), a_t))
                probs = F.softmax(logits, axis=-1)
                ent = F.neg(F.mean(F.sum(F.mul(probs, logp_all), axis=-1)))
                v = F.reshape(self.net.critic(Tensor(obs.astype(np.float32))), (-1,))
                v_loss = F.mse_loss(v, Tensor(batch["ret"][idx].astype(np.float32)))
                loss = F.add(F.sub(F.neg(F.mean(surr)), F.mul(self.entropy, ent)), F.mul(self.value_coef, v_loss))
                self.opt.zero_grad()
                loss.backward()
                clip_grad_norm(self.net.parameters(), 0.5 * 10)
                self.opt.step()
                stats["policy_loss"].append(-float(F.mean(surr).data))
                stats["value_loss"].append(float(v_loss.data))
                stats["entropy"].append(float(ent.data))
                stats["approx_kl"].append(float(np.mean(batch["logp"][idx] - logp.data)))
        return {k: float(np.mean(v)) for k, v in stats.items()}

    def train(self, make_env: Callable[[int], object], iterations: int, n_envs: int = 8, steps_per_env: int = 64,
              eval_fn: Optional[Callable[["PPO"], float]] = None, eval_every: int = 5, keep_best: bool = False,
              maximize: bool = True) -> Dict[str, list]:
        """Run ``iterations`` PPO iterations.

        With ``keep_best`` the actor-critic is checkpointed whenever ``eval_fn``
        (a validation score; larger is better unless ``maximize`` is False)
        improves, and the best checkpoint is restored at the end — model
        selection that guards against late policy collapse."""
        envs = [make_env(i) for i in range(n_envs)]
        hist = {"iteration": [], "mean_return": [], "eval": [], "entropy": [], "time": []}
        best, best_state, best_it = None, None, None
        t0 = time.time()
        for it in range(1, iterations + 1):
            batch, rets, _infos = self.collect(envs, steps_per_env)
            stats = self.update(batch)
            if it % eval_every == 0 or it == iterations:
                score = float(eval_fn(self)) if eval_fn else float("nan")
                hist["iteration"].append(it)
                hist["mean_return"].append(float(np.mean(rets)) if rets else float("nan"))
                hist["eval"].append(score)
                hist["entropy"].append(stats["entropy"])
                hist["time"].append(time.time() - t0)
                if keep_best and eval_fn is not None:
                    better = best is None or (score > best if maximize else score < best)
                    if better:
                        best, best_it = score, it
                        best_state = {k: v.copy() for k, v in self.net.state_dict().items()}
        if keep_best and best_state is not None:
            self.net.load_state_dict(best_state)
            hist["best_eval"], hist["best_iteration"] = best, best_it
        return hist

    def greedy_rollout(self, env) -> Dict[str, object]:
        obs, mask = env.reset()
        total, actions, info = 0.0, [], {}
        for _ in range(1000):
            a, _lp, _v, _p = self.net.act(obs, mask, self.rng, greedy=True)
            obs, r, done, info = env.step(a)
            mask = info["mask"]
            total += r
            actions.append(a)
            if done:
                break
        return {"return": total, "actions": actions, "info": info}


class Reinforce:
    """REINFORCE with a learned value baseline."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128, lr: float = 3e-3, gamma: float = 1.0,
                 entropy: float = 0.01, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.net = ActorCritic(obs_dim, n_actions, hidden, rng=self.rng)
        self.opt = make_optimizer("adam", self.net.parameters(), lr)
        self.gamma, self.entropy = gamma, entropy

    def train(self, make_env, iterations: int, episodes_per_iter: int = 16, eval_fn=None, eval_every: int = 5):
        env = make_env(0)
        hist = {"iteration": [], "mean_return": [], "eval": []}
        for it in range(1, iterations + 1):
            obs_l, mask_l, act_l, ret_l, ep_rets = [], [], [], [], []
            for _ in range(episodes_per_iter):
                obs, mask = env.reset()
                rews = []
                for _ in range(1000):
                    a, _lp, _v, _p = self.net.act(obs, mask, self.rng)
                    obs_l.append(obs)
                    mask_l.append(mask)
                    act_l.append(a)
                    obs, r, done, info = env.step(a)
                    mask = info["mask"]
                    rews.append(r)
                    if done:
                        break
                g, rets = 0.0, []
                for r in reversed(rews):
                    g = r + self.gamma * g
                    rets.append(g)
                ret_l.extend(rets[::-1])
                ep_rets.append(sum(rews))
            obs_a, mask_a = np.asarray(obs_l), np.asarray(mask_l)
            acts = np.asarray(act_l, dtype=np.int64)
            rets_a = np.asarray(ret_l, dtype=np.float32)
            v = F.reshape(self.net.critic(Tensor(obs_a.astype(np.float32))), (-1,))
            adv = rets_a - v.data
            logp_all = F.log_softmax(self.net.logits(obs_a, mask_a), axis=-1)
            logp = logp_all[np.arange(len(acts)), acts]
            probs = F.exp(logp_all)
            ent = F.neg(F.mean(F.sum(F.mul(probs, logp_all), axis=-1)))
            loss = F.add(F.neg(F.mean(F.mul(logp, Tensor(adv.astype(np.float32))))),
                         F.sub(F.mul(0.5, F.mse_loss(v, Tensor(rets_a))), F.mul(self.entropy, ent)))
            self.opt.zero_grad()
            loss.backward()
            clip_grad_norm(self.net.parameters(), 5.0)
            self.opt.step()
            if it % eval_every == 0 or it == iterations:
                hist["iteration"].append(it)
                hist["mean_return"].append(float(np.mean(ep_rets)))
                hist["eval"].append(float(eval_fn(self)) if eval_fn else float("nan"))
        return hist

    def greedy_rollout(self, env):
        return PPO.greedy_rollout(self, env)
