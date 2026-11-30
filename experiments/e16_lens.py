"""E16 — Lens construction by sequential layer placement (AlphaChip analogy).

"Lens construction occurs by layer-after-layer assembly of a convolutional
neural network according to a trained reinforcement learning agent that
steers the type and specification and depth of each layer … CNN-Encoder
construction by greedy feature-identifier selection … gradual addition of
convolutional layers of dimension C_i × C_o × K × K."

Task (feature identification): recover the three latent factors driving the
vision node D1 from its 32×32 images.  An architecture is a sequence of up to
three stride-2 conv layers (K ∈ {1,3,5}, C_o ∈ {4,8,16}) + global pooling +
linear read-out, scored by validation NMSE after a short training run.
Methods: the documents' greedy construction, random search, and a REINFORCE
placement policy (autoregressive, AlphaChip-style).
"""
import time

import numpy as np

from common import fig_path, load_data, default_world, log, save_result

from creation.autodiff import Tensor, no_grad
from creation.autodiff import functional as F
from creation.drl import CachedEvaluator, LayerSpace, greedy_construction, random_search, reinforce_search
from creation.nn import Conv2d, Linear, Module
from creation.optim import TrainConfig, train_loop
from creation.viz import plots


class Lens(Module):
    def __init__(self, arch, n_out=3, seed=0):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.convs, c_in = [], 1
        for k, c in arch:
            self.convs.append(Conv2d(c_in, c, k, stride=2, padding=k // 2, rng=rng))
            c_in = c
        self.head = Linear(2 * c_in, n_out, rng=rng)

    def forward(self, x):
        h = x
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
        pooled = F.concat([F.mean(h, axis=(2, 3)), F.max(h, axis=(2, 3))], axis=-1)
        return self.head(pooled)


def make_eval(X, Z, Xv, Zv, steps=250, seed=0):
    def evaluate(arch):
        net = Lens(arch, Z.shape[1], seed)
        cfg = TrainConfig(steps=steps, lr=4e-3, batch_size=64, eval_every=steps, warmup=20, seed=seed)
        train_loop(net.parameters(), lambda idx: F.mse_loss(net(Tensor(X[idx])), Tensor(Z[idx])), len(X), cfg)
        with no_grad():
            p = net(Tensor(Xv)).data
        return float(np.sum((p - Zv) ** 2) / np.sum((Zv - Zv.mean(0)) ** 2))
    return evaluate


if __name__ == "__main__":
    world = default_world()
    data = load_data(world)
    node = world.spec.nodes[world.node_index["D1"]]
    imgs = data.shaped("D1", "train")[:6000][:, None]
    vimgs = data.shaped("D1", "val")[:1000][:, None]
    timgs = data.shaped("D1", "test")[:1000][:, None]
    groups = list(node.groups)
    Z = data.latents["train"]["z"][:6000, groups, 0].astype(np.float32)
    Zv = data.latents["val"]["z"][:1000, groups, 0].astype(np.float32)
    Zt = data.latents["test"]["z"][:1000, groups, 0].astype(np.float32)
    space = LayerSpace(kernels=(1, 3, 5), channels=(4, 8, 16), max_layers=3)
    log(f"design space: {space.size()} architectures")
    evaluate = CachedEvaluator(make_eval(imgs, Z, vimgs, Zv))
    t0 = time.time()
    greedy = greedy_construction(space, evaluate)
    log(f"greedy: {greedy['arch']} {greedy['loss']:.4f} ({greedy['evaluations']} evaluations)")
    budget = 30
    rnd = random_search(space, CachedEvaluator(evaluate.fn), budget, seed=1)
    log(f"random: {rnd['arch']} {rnd['loss']:.4f}")
    rl_eval = CachedEvaluator(evaluate.fn)
    rl = reinforce_search(space, rl_eval, budget, seed=2)
    log(f"REINFORCE: {rl['arch']} {rl['loss']:.4f}; greedy policy {rl['greedy_policy_arch']} {rl['greedy_policy_loss']}")

    final = {}
    long_eval = make_eval(imgs, Z, timgs, Zt, steps=1200, seed=3)
    for name, arch in (("greedy", greedy["arch"]), ("random", rnd["arch"]), ("reinforce", rl["arch"]),
                       ("minimal 1×(3,4)", ((3, 4),)), ("largest 3×(5,16)", ((5, 16), (5, 16), (5, 16)))):
        final[name] = {"arch": [list(a) for a in arch], "test_nmse_long": long_eval(arch)}
        log(f"final {name}: {arch} test {final[name]['test_nmse_long']:.4f}")

    fig, axes = plots.plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(range(1, len(rnd["curve"]) + 1), rnd["curve"], label="random search", color=plots.PALETTE[8])
    axes[0].plot(range(1, len(rl["curve"]) + 1), rl["curve"], label="REINFORCE placement", color=plots.PALETTE[0])
    axes[0].axhline(greedy["loss"], color=plots.PALETTE[1], ls="--", label=f"greedy ({greedy['evaluations']} evals)")
    axes[0].set_xlabel("architectures evaluated")
    axes[0].set_ylabel("best validation NMSE so far")
    axes[0].set_yscale("log")
    axes[0].set_title("E16 · Lens construction (819-architecture space)")
    axes[0].legend()
    plots.bars(axes[1], list(final.keys()), [v["test_nmse_long"] for v in final.values()],
               title="Constructed lenses retrained longer: test NMSE of latent factors", ylabel="test NMSE", logy=True)
    plots.save(fig, fig_path("e16_lens"))
    save_result("e16_lens", {"space_size": space.size(), "greedy": {**greedy, "arch": [list(a) for a in greedy["arch"]]},
                             "random": {**rnd, "arch": [list(a) for a in rnd["arch"]]},
                             "reinforce": {k: (v if not isinstance(v, tuple) else [list(a) for a in v]) for k, v in rl.items()},
                             "final": final, "seconds": time.time() - t0})
    log("done")
