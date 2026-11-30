"""Layers, optimisers and the training loop."""
import numpy as np
import pytest

from creation import nn
from creation.autodiff import Tensor, check_gradients, default_dtype, no_grad
from creation.autodiff import functional as F
from creation.optim import TrainConfig, make_optimizer, train_loop


def _scalar(out):
    w = np.random.default_rng(5).normal(size=out.shape)
    return F.sum(F.mul(out, Tensor(w, dtype=np.float64)))


def test_layer_gradients():
    rng = np.random.default_rng(0)
    with default_dtype(np.float64):
        layers = {
            "mlp": (nn.MLP([5, 8, 3], layernorm=True, rng=rng), (4, 5)),
            "gated": (nn.GatedLinear(5, 3, rng=rng), (4, 5)),
            "lowrank": (nn.LowRankLinear(5, 3, 2, rng=rng), (4, 5)),
            "resblock": (nn.ResidualBlock(5, 7, rng=rng), (4, 5)),
            "conv": (nn.Conv2d(2, 3, 3, stride=2, padding=1, rng=rng), (2, 2, 6, 6)),
            "deconv": (nn.ConvTranspose2d(2, 3, 4, stride=2, padding=1, rng=rng), (2, 2, 3, 3)),
            "gru": (nn.GRU(3, 4, rng=rng), (2, 5, 3)),
            "cnnrnn": (nn.CNNRNN(3, 4, 5, kernel=3, stride=2, rng=rng), (2, 8, 3)),
        }
        for name, (layer, shape) in layers.items():
            x = Tensor(rng.normal(size=shape), requires_grad=True, dtype=np.float64)

            def fn(layer=layer, x=x):
                out = layer(x)
                return _scalar(out[0] if isinstance(out, tuple) else out)

            rep = check_gradients(fn, [x] + layer.parameters(), name=name, max_elements=12)
            assert rep.passed, (name, rep)


@pytest.mark.parametrize("opt", ["sgd", "momentum", "nesterov", "rmsprop", "adam", "adamw", "adagrad", "lion"])
def test_optimizers_minimise_quadratic(opt):
    rng = np.random.default_rng(1)
    target = rng.normal(size=(6,))
    w = nn.Parameter(np.zeros(6))
    lr = {"sgd": 0.1, "momentum": 0.05, "nesterov": 0.05, "rmsprop": 0.02, "adam": 0.05, "adamw": 0.05,
          "adagrad": 0.5, "lion": 0.01}[opt]
    o = make_optimizer(opt, [w], lr)
    for _ in range(600):
        loss = F.sum(F.square(F.sub(w, Tensor(target))))
        o.zero_grad()
        loss.backward()
        o.step()
    assert np.max(np.abs(w.data - target)) < 0.05, (opt, w.data, target)


def test_train_loop_regression():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(2000, 4)).astype(np.float32)
    y = (np.sin(X[:, :1] * 2) + X[:, 1:2] * X[:, 2:3]).astype(np.float32)
    net = nn.MLP([4, 64, 64, 1], rng=rng)

    def loss_fn(idx):
        return F.mse_loss(net(Tensor(X[idx])), Tensor(y[idx]))

    def eval_fn():
        with no_grad():
            return float(F.mse_loss(net(Tensor(X[:400])), Tensor(y[:400])).data)

    start = eval_fn()
    hist = train_loop(net.parameters(), loss_fn, len(X), TrainConfig(steps=1500, lr=3e-3, eval_every=300), eval_fn)
    assert hist["best_val"] < 0.1 * start
