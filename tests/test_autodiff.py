"""Finite-difference checks of every differentiable operation (float64)."""
import numpy as np
import pytest

from creation.autodiff import Tensor, check_gradients, default_dtype
from creation.autodiff import functional as F

RNG = np.random.default_rng(1234)


def T(*shape, scale=1.0, positive=False):
    data = RNG.normal(size=shape) * scale
    if positive:
        data = np.abs(data) + 0.5
    return Tensor(data, requires_grad=True, dtype=np.float64)


def weighted(out: Tensor) -> Tensor:
    """Contract an output with a fixed random tensor to get a scalar."""
    w = np.random.default_rng(99).normal(size=out.shape)
    return F.sum(F.mul(out, Tensor(w, dtype=np.float64)))


UNARY = {
    "exp": F.exp, "tanh": F.tanh, "sigmoid": F.sigmoid, "gelu": F.gelu, "softplus": F.softplus,
    "silu": F.silu, "elu": F.elu, "leaky_relu": F.leaky_relu, "sin": F.sin, "cos": F.cos,
    "square": F.square, "neg": F.neg,
}


@pytest.mark.parametrize("name", sorted(UNARY))
def test_unary(name):
    with default_dtype(np.float64):
        x = T(4, 5)
        rep = check_gradients(lambda: weighted(UNARY[name](x)), [x], name=name)
    assert rep.passed, rep


def test_log_sqrt_pow():
    with default_dtype(np.float64):
        x = T(3, 4, positive=True)
        for fn in (F.log, F.sqrt, lambda a: F.power(a, 2.5), lambda a: F.power(a, Tensor(1.7, dtype=np.float64))):
            rep = check_gradients(lambda: weighted(fn(x)), [x])
            assert rep.passed, rep


def test_binary_broadcast():
    with default_dtype(np.float64):
        a, b = T(4, 1, 3), T(5, 3)
        for fn in (F.add, F.sub, F.mul, F.maximum, F.minimum):
            rep = check_gradients(lambda: weighted(fn(a, b)), [a, b])
            assert rep.passed, (fn, rep)
        c = T(5, 3, positive=True)
        rep = check_gradients(lambda: weighted(F.div(a, c)), [a, c])
        assert rep.passed, rep


def test_reductions():
    with default_dtype(np.float64):
        x = T(3, 4, 5)
        for fn in (lambda a: F.sum(a, axis=1), lambda a: F.mean(a, axis=(0, 2), keepdims=True),
                   lambda a: F.max(a, axis=2), lambda a: F.logsumexp(a, axis=1), lambda a: F.var(a, axis=-1),
                   lambda a: F.norm(a, axis=0)):
            rep = check_gradients(lambda: weighted(fn(x)), [x])
            assert rep.passed, rep


def test_shapes_concat_split():
    with default_dtype(np.float64):
        a, b, c = T(2, 3), T(2, 4), T(2, 2)
        rep = check_gradients(lambda: weighted(F.concat([a, b, c], axis=1)), [a, b, c], name="concat ⊕")
        assert rep.passed, rep
        x = T(3, 9)

        def fn():
            parts = F.split(x, [2, 3, 4], axis=1)
            return F.sum(F.mul(parts[0], parts[0])) + F.sum(F.tanh(parts[1])) + weighted(parts[2])

        rep = check_gradients(fn, [x], name="delegation-split")
        assert rep.passed, rep
        y = T(2, 3, 4)
        for fn2 in (lambda t: F.transpose(t, (2, 0, 1)), lambda t: F.reshape(t, (6, 4)),
                    lambda t: t[:, 1:, ::2], lambda t: t[np.array([0, 1, 1]), :, 2],
                    lambda t: F.pad(t, ((0, 0), (1, 2), (0, 1))), lambda t: F.stack([t, F.tanh(t)], axis=1),
                    lambda t: F.repeat_interleave(t, 3, axis=1)):
            rep = check_gradients(lambda: weighted(fn2(y)), [y])
            assert rep.passed, rep


def test_linear_algebra():
    with default_dtype(np.float64):
        a, b = T(3, 4), T(4, 5)
        assert check_gradients(lambda: weighted(F.matmul(a, b)), [a, b]).passed
        batch = T(2, 3, 4)
        assert check_gradients(lambda: weighted(F.matmul(batch, b)), [batch, b]).passed
        x, w, bias = T(6, 4), T(4, 3), T(3)
        assert check_gradients(lambda: weighted(F.linear(x, w, bias)), [x, w, bias]).passed
        A = Tensor(RNG.normal(size=(4, 4)) + 4 * np.eye(4), requires_grad=True, dtype=np.float64)
        B = T(4, 2)
        assert check_gradients(lambda: weighted(F.solve(A, B)), [A, B]).passed
        assert check_gradients(lambda: F.logdet(A), [A]).passed
        assert check_gradients(lambda: weighted(F.inv(A)), [A]).passed


def test_nn_primitives():
    with default_dtype(np.float64):
        x = T(5, 6)
        assert check_gradients(lambda: weighted(F.softmax(x)), [x]).passed
        assert check_gradients(lambda: weighted(F.log_softmax(x)), [x]).passed
        targets = np.array([0, 3, 5, 1, 2])
        assert check_gradients(lambda: F.cross_entropy(x, targets), [x]).passed
        y = T(5, 6)
        assert check_gradients(lambda: F.mse_loss(x, y), [x, y]).passed
        assert check_gradients(lambda: F.huber_loss(x, y, 0.5), [x, y]).passed
        g, b = T(6), T(6)
        assert check_gradients(lambda: weighted(F.layer_norm(x, g, b)), [x, g, b]).passed


@pytest.mark.parametrize("stride,padding", [(1, 0), (1, 1), (2, 1), (2, 0)])
def test_conv2d(stride, padding):
    with default_dtype(np.float64):
        x, w, b = T(2, 3, 7, 6), T(4, 3, 3, 3), T(4)
        rep = check_gradients(lambda: weighted(F.conv2d(x, w, b, stride=stride, padding=padding)), [x, w, b])
        assert rep.passed, rep


@pytest.mark.parametrize("stride,padding,out_pad", [(1, 0, 0), (2, 1, 0), (2, 1, 1), (2, 0, 0)])
def test_conv_transpose2d(stride, padding, out_pad):
    with default_dtype(np.float64):
        x, w, b = T(2, 3, 4, 5), T(3, 2, 4, 4), T(2)
        rep = check_gradients(
            lambda: weighted(F.conv_transpose2d(x, w, b, stride=stride, padding=padding, output_padding=out_pad)),
            [x, w, b])
        assert rep.passed, rep


def test_conv_transpose_is_adjoint_of_conv():
    """<conv(x), y> == <x, conv_transpose(y)> for matching hyper-parameters."""
    with default_dtype(np.float64):
        x = RNG.normal(size=(2, 3, 8, 8))
        w = RNG.normal(size=(5, 3, 4, 4))
        y_shape = F.conv2d(Tensor(x), Tensor(w), stride=2, padding=1).shape
        y = RNG.normal(size=y_shape)
        lhs = np.sum(F.conv2d(Tensor(x), Tensor(w), stride=2, padding=1).data * y)
        rhs = np.sum(x * F.conv_transpose2d(Tensor(y), Tensor(w), stride=2, padding=1).data)
        assert abs(lhs - rhs) < 1e-8 * max(1.0, abs(lhs))


def test_pool_upsample_conv1d():
    with default_dtype(np.float64):
        x = T(2, 3, 4, 6)
        assert check_gradients(lambda: weighted(F.avg_pool2d(x, 2)), [x]).passed
        assert check_gradients(lambda: weighted(F.max_pool2d(x, 2)), [x]).passed
        assert check_gradients(lambda: weighted(F.upsample_nearest2d(x, 2)), [x]).passed
        s, w = T(2, 3, 11), T(4, 3, 5)
        assert check_gradients(lambda: weighted(F.conv1d(s, w, stride=2, padding=2)), [s, w]).passed


def test_gru_step():
    with default_dtype(np.float64):
        xp, h, U, bh = T(3, 12), T(3, 4), T(4, 12), T(12)
        rep = check_gradients(lambda: weighted(F.gru_step(xp, h, U, bh)), [xp, h, U, bh])
        assert rep.passed, rep


def test_retain_graph_multiple_backward():
    with default_dtype(np.float64):
        x = T(3, 3)
        y = F.tanh(F.matmul(x, x))
        y.backward(np.ones((3, 3)), retain_graph=True)
        g1 = x.grad.copy()
        x.grad = None
        y.backward(2.0 * np.ones((3, 3)), retain_graph=True)
        assert np.allclose(x.grad, 2.0 * g1)


def test_forward_mode_matches_reverse():
    from creation.autodiff import forward as fw
    with default_dtype(np.float64):
        W = RNG.normal(size=(4, 3))
        x = RNG.normal(size=(5, 4))
        d = RNG.normal(size=(4, 3))

        def f_dual(params):
            return fw.square_norm(fw.tanh(fw.Dual(x) @ params[0]))

        dd = fw.directional_derivative(f_dual, [W], [d])
        Wt = Tensor(W, requires_grad=True, dtype=np.float64)
        out = F.sum(F.square(F.tanh(F.matmul(Tensor(x, dtype=np.float64), Wt))))
        out.backward()
        assert abs(dd - np.sum(Wt.grad * d)) < 1e-9
