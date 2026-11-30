"""Differentiable operations with hand-derived backward rules.

Every function returns a :class:`~creation.autodiff.tensor.Tensor`.  The
backward closures implement the exact matrix calculus of each operation; the
test-suite checks all of them against central finite differences in float64.

Notation used in the docstrings: ``g`` is the upstream gradient dL/d(out).
The document symbol ``⊕`` (direct sum / concatenation) is :func:`concat`, and
the "delegation-split" (inverse concatenation) is :func:`split`.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from .tensor import Tensor, as_tensor, make_result, unbroadcast

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def _pair(v) -> Tuple[int, int]:
    if isinstance(v, (tuple, list)):
        return int(v[0]), int(v[1])
    return int(v), int(v)


# ==========================================================================
# elementwise binary operations
# ==========================================================================
def add(a, b) -> Tensor:
    a, b = as_tensor(a), as_tensor(b)

    def backward(g):
        if a.requires_grad:
            a._accum(unbroadcast(g, a.shape))
        if b.requires_grad:
            b._accum(unbroadcast(g, b.shape))

    return make_result(a.data + b.data, (a, b), backward, "add")


def sub(a, b) -> Tensor:
    a, b = as_tensor(a), as_tensor(b)

    def backward(g):
        if a.requires_grad:
            a._accum(unbroadcast(g, a.shape))
        if b.requires_grad:
            b._accum(unbroadcast(-g, b.shape))

    return make_result(a.data - b.data, (a, b), backward, "sub")


def mul(a, b) -> Tensor:
    a, b = as_tensor(a), as_tensor(b)

    def backward(g):
        if a.requires_grad:
            a._accum(unbroadcast(g * b.data, a.shape))
        if b.requires_grad:
            b._accum(unbroadcast(g * a.data, b.shape))

    return make_result(a.data * b.data, (a, b), backward, "mul")


def div(a, b) -> Tensor:
    a, b = as_tensor(a), as_tensor(b)
    out = a.data / b.data

    def backward(g):
        if a.requires_grad:
            a._accum(unbroadcast(g / b.data, a.shape))
        if b.requires_grad:
            b._accum(unbroadcast(-g * out / b.data, b.shape))

    return make_result(out, (a, b), backward, "div")


def power(a, exponent) -> Tensor:
    a = as_tensor(a)
    if isinstance(exponent, Tensor):
        b = exponent
        out = np.power(a.data, b.data)

        def backward(g):
            if a.requires_grad:
                a._accum(unbroadcast(g * b.data * np.power(a.data, b.data - 1), a.shape))
            if b.requires_grad:
                b._accum(unbroadcast(g * out * np.log(np.maximum(a.data, 1e-30)), b.shape))

        return make_result(out, (a, b), backward, "pow")
    p = float(exponent)
    out = np.power(a.data, p)

    def backward(g):
        a._accum(g * p * np.power(a.data, p - 1.0))

    return make_result(out, (a,), backward, "pow")


def maximum(a, b) -> Tensor:
    a, b = as_tensor(a), as_tensor(b)
    mask = a.data >= b.data

    def backward(g):
        if a.requires_grad:
            a._accum(unbroadcast(g * mask, a.shape))
        if b.requires_grad:
            b._accum(unbroadcast(g * (~mask), b.shape))

    return make_result(np.where(mask, a.data, b.data), (a, b), backward, "maximum")


def minimum(a, b) -> Tensor:
    a, b = as_tensor(a), as_tensor(b)
    mask = a.data <= b.data

    def backward(g):
        if a.requires_grad:
            a._accum(unbroadcast(g * mask, a.shape))
        if b.requires_grad:
            b._accum(unbroadcast(g * (~mask), b.shape))

    return make_result(np.where(mask, a.data, b.data), (a, b), backward, "minimum")


def where(condition, a, b) -> Tensor:
    cond = np.asarray(condition.data if isinstance(condition, Tensor) else condition, dtype=bool)
    a, b = as_tensor(a), as_tensor(b)

    def backward(g):
        if a.requires_grad:
            a._accum(unbroadcast(g * cond, a.shape))
        if b.requires_grad:
            b._accum(unbroadcast(g * (~cond), b.shape))

    return make_result(np.where(cond, a.data, b.data), (a, b), backward, "where")


# ==========================================================================
# elementwise unary operations
# ==========================================================================
def neg(a) -> Tensor:
    a = as_tensor(a)
    return make_result(-a.data, (a,), lambda g: a._accum(-g), "neg")


def exp(a) -> Tensor:
    a = as_tensor(a)
    out = np.exp(a.data)
    return make_result(out, (a,), lambda g: a._accum(g * out), "exp")


def log(a) -> Tensor:
    a = as_tensor(a)
    return make_result(np.log(a.data), (a,), lambda g: a._accum(g / a.data), "log")


def sqrt(a) -> Tensor:
    a = as_tensor(a)
    out = np.sqrt(a.data)
    return make_result(out, (a,), lambda g: a._accum(g * 0.5 / out), "sqrt")


def square(a) -> Tensor:
    a = as_tensor(a)
    return make_result(a.data * a.data, (a,), lambda g: a._accum(2.0 * g * a.data), "square")


def abs(a) -> Tensor:  # noqa: A001 - mirrors numpy naming
    a = as_tensor(a)
    return make_result(np.abs(a.data), (a,), lambda g: a._accum(g * np.sign(a.data)), "abs")


def sin(a) -> Tensor:
    a = as_tensor(a)
    return make_result(np.sin(a.data), (a,), lambda g: a._accum(g * np.cos(a.data)), "sin")


def cos(a) -> Tensor:
    a = as_tensor(a)
    return make_result(np.cos(a.data), (a,), lambda g: a._accum(-g * np.sin(a.data)), "cos")


def tanh(a) -> Tensor:
    a = as_tensor(a)
    out = np.tanh(a.data)
    return make_result(out, (a,), lambda g: a._accum(g * (1.0 - out * out)), "tanh")


def sigmoid(a) -> Tensor:
    a = as_tensor(a)
    out = 0.5 * (1.0 + np.tanh(0.5 * a.data))
    return make_result(out, (a,), lambda g: a._accum(g * out * (1.0 - out)), "sigmoid")


def relu(a) -> Tensor:
    a = as_tensor(a)
    mask = a.data > 0
    return make_result(a.data * mask, (a,), lambda g: a._accum(g * mask), "relu")


def leaky_relu(a, slope: float = 0.01) -> Tensor:
    a = as_tensor(a)
    factor = np.where(a.data > 0, 1.0, slope).astype(a.data.dtype)
    return make_result(a.data * factor, (a,), lambda g: a._accum(g * factor), "leaky_relu")


def elu(a, alpha: float = 1.0) -> Tensor:
    a = as_tensor(a)
    pos = a.data > 0
    out = np.where(pos, a.data, alpha * (np.exp(np.minimum(a.data, 0.0)) - 1.0)).astype(a.data.dtype)
    return make_result(out, (a,), lambda g: a._accum(g * np.where(pos, 1.0, out + alpha)), "elu")


def gelu(a) -> Tensor:
    """GELU, tanh approximation: 0.5 x (1 + tanh(sqrt(2/pi)(x + 0.044715 x^3)))."""
    a = as_tensor(a)
    x = a.data
    inner = _SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)
    t = np.tanh(inner)
    out = 0.5 * x * (1.0 + t)

    def backward(g):
        d_inner = _SQRT_2_OVER_PI * (1.0 + 3.0 * 0.044715 * x * x)
        a._accum(g * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * d_inner))

    return make_result(out, (a,), backward, "gelu")


def softplus(a) -> Tensor:
    a = as_tensor(a)
    x = a.data
    out = np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)
    sig = 0.5 * (1.0 + np.tanh(0.5 * x))
    return make_result(out.astype(x.dtype), (a,), lambda g: a._accum(g * sig), "softplus")


def silu(a) -> Tensor:
    a = as_tensor(a)
    x = a.data
    sig = 0.5 * (1.0 + np.tanh(0.5 * x))
    out = x * sig
    return make_result(out, (a,), lambda g: a._accum(g * (sig + x * sig * (1.0 - sig))), "silu")


def clip(a, low: Optional[float] = None, high: Optional[float] = None) -> Tensor:
    a = as_tensor(a)
    x = a.data
    mask = np.ones_like(x, dtype=bool)
    if low is not None:
        mask &= x >= low
    if high is not None:
        mask &= x <= high
    out = np.clip(x, low, high)
    return make_result(out, (a,), lambda g: a._accum(g * mask), "clip")


ACTIVATIONS = {
    "identity": lambda x: x,
    "linear": lambda x: x,
    "tanh": tanh,
    "sigmoid": sigmoid,
    "relu": relu,
    "leaky_relu": leaky_relu,
    "elu": elu,
    "gelu": gelu,
    "softplus": softplus,
    "silu": silu,
}


def activation(name: str):
    if name not in ACTIVATIONS:
        raise KeyError(f"unknown activation '{name}'; choose from {sorted(ACTIVATIONS)}")
    return ACTIVATIONS[name]


# ==========================================================================
# reductions
# ==========================================================================
def _normalize_axes(axis, ndim):
    if axis is None:
        return tuple(range(ndim))
    if isinstance(axis, int):
        axis = (axis,)
    return tuple(sorted(a % ndim for a in axis))


def _expand_to(g: np.ndarray, shape, axes, keepdims: bool) -> np.ndarray:
    if not keepdims:
        for ax in axes:
            g = np.expand_dims(g, ax)
    return np.broadcast_to(g, shape)


def sum(a, axis=None, keepdims: bool = False) -> Tensor:  # noqa: A001
    a = as_tensor(a)
    axes = _normalize_axes(axis, a.ndim)
    out = np.sum(a.data, axis=axes, keepdims=keepdims)
    return make_result(np.asarray(out), (a,), lambda g: a._accum(_expand_to(g, a.shape, axes, keepdims)), "sum")


def mean(a, axis=None, keepdims: bool = False) -> Tensor:
    a = as_tensor(a)
    axes = _normalize_axes(axis, a.ndim)
    count = 1
    for ax in axes:
        count *= a.shape[ax]
    out = np.mean(a.data, axis=axes, keepdims=keepdims)
    return make_result(np.asarray(out, dtype=a.data.dtype), (a,),
                       lambda g: a._accum(_expand_to(g / count, a.shape, axes, keepdims)), "mean")


def max(a, axis=None, keepdims: bool = False) -> Tensor:  # noqa: A001
    a = as_tensor(a)
    axes = _normalize_axes(axis, a.ndim)
    out_keep = np.max(a.data, axis=axes, keepdims=True)
    mask = (a.data == out_keep)
    counts = mask.sum(axis=axes, keepdims=True)
    out = out_keep if keepdims else np.squeeze(out_keep, axis=axes)

    def backward(g):
        gk = g if keepdims else _expand_to(g, out_keep.shape, axes, False).reshape(out_keep.shape)
        a._accum(mask * (gk / counts))

    return make_result(np.asarray(out), (a,), backward, "max")


def min(a, axis=None, keepdims: bool = False) -> Tensor:  # noqa: A001
    return neg(max(neg(a), axis=axis, keepdims=keepdims))


def logsumexp(a, axis=-1, keepdims: bool = False) -> Tensor:
    a = as_tensor(a)
    axes = _normalize_axes(axis, a.ndim)
    m = np.max(a.data, axis=axes, keepdims=True)
    e = np.exp(a.data - m)
    s = np.sum(e, axis=axes, keepdims=True)
    out_keep = np.log(s) + m
    soft = e / s
    out = out_keep if keepdims else np.squeeze(out_keep, axis=axes)

    def backward(g):
        gk = g if keepdims else _expand_to(g, out_keep.shape, axes, False).reshape(out_keep.shape)
        a._accum(gk * soft)

    return make_result(np.asarray(out), (a,), backward, "logsumexp")


def var(a, axis=None, keepdims: bool = False, ddof: int = 0) -> Tensor:
    a = as_tensor(a)
    axes = _normalize_axes(axis, a.ndim)
    count = 1
    for ax in axes:
        count *= a.shape[ax]
    centered = sub(a, mean(a, axis=axes, keepdims=True))
    return div(sum(square(centered), axis=axes, keepdims=keepdims), float(count - ddof))


def std(a, axis=None, keepdims: bool = False, eps: float = 0.0) -> Tensor:
    return sqrt(add(var(a, axis=axis, keepdims=keepdims), eps))


def norm(a, axis=None, keepdims: bool = False, eps: float = 1e-12) -> Tensor:
    return sqrt(add(sum(square(a), axis=axis, keepdims=keepdims), eps))


# ==========================================================================
# shape manipulation, ⊕ and delegation-split
# ==========================================================================
def reshape(a, shape) -> Tensor:
    a = as_tensor(a)
    in_shape = a.shape
    return make_result(a.data.reshape(shape), (a,), lambda g: a._accum(g.reshape(in_shape)), "reshape")


def flatten(a, start_dim: int = 1) -> Tensor:
    a = as_tensor(a)
    start_dim = start_dim % max(a.ndim, 1)
    lead = a.shape[:start_dim]
    return reshape(a, lead + (-1,))


def transpose(a, axes=None) -> Tensor:
    a = as_tensor(a)
    if axes is None:
        axes = tuple(reversed(range(a.ndim)))
    axes = tuple(axes)
    inverse = tuple(np.argsort(axes))
    return make_result(np.transpose(a.data, axes), (a,), lambda g: a._accum(np.transpose(g, inverse)), "transpose")


def swapaxes(a, ax1: int, ax2: int) -> Tensor:
    a = as_tensor(a)
    axes = list(range(a.ndim))
    axes[ax1], axes[ax2] = axes[ax2], axes[ax1]
    return transpose(a, axes)


def expand_dims(a, axis: int) -> Tensor:
    a = as_tensor(a)
    return reshape(a, np.expand_dims(a.data, axis).shape)


def squeeze(a, axis=None) -> Tensor:
    a = as_tensor(a)
    return reshape(a, np.squeeze(a.data, axis=axis).shape)


def broadcast_to(a, shape) -> Tensor:
    a = as_tensor(a)
    in_shape = a.shape
    return make_result(np.broadcast_to(a.data, shape), (a,), lambda g: a._accum(unbroadcast(g, in_shape)), "broadcast_to")


def concat(tensors: Sequence, axis: int = -1) -> Tensor:
    """Direct sum ⊕ of tensors along ``axis``; the gradient is split back."""
    tensors = [as_tensor(t) for t in tensors]
    axis_n = axis % tensors[0].ndim
    sizes = [t.shape[axis_n] for t in tensors]
    bounds = np.cumsum([0] + sizes)
    out = np.concatenate([t.data for t in tensors], axis=axis_n)

    def backward(g):
        index = [slice(None)] * g.ndim
        for t, lo, hi in zip(tensors, bounds[:-1], bounds[1:]):
            if t.requires_grad:
                index[axis_n] = slice(int(lo), int(hi))
                t._accum(g[tuple(index)])

    return make_result(out, tensors, backward, "concat")


def split(a, sections: Union[int, Sequence[int]], axis: int = -1) -> List[Tensor]:
    """Delegation-split (inverse concatenation) of ``a`` along ``axis``.

    ``sections`` is either the number of equal parts or a list of part sizes.
    """
    a = as_tensor(a)
    axis_n = axis % a.ndim
    total = a.shape[axis_n]
    if isinstance(sections, int):
        if total % sections:
            raise ValueError(f"cannot split axis of size {total} into {sections} equal parts")
        sizes = [total // sections] * sections
    else:
        sizes = [int(s) for s in sections]
        if np.sum(sizes) != total:
            raise ValueError(f"split sizes {sizes} do not add up to {total}")
    outputs = []
    start = 0
    for size in sizes:
        index = [slice(None)] * a.ndim
        index[axis_n] = slice(start, start + size)
        outputs.append(getitem(a, tuple(index)))
        start += size
    return outputs


def stack(tensors: Sequence, axis: int = 0) -> Tensor:
    tensors = [as_tensor(t) for t in tensors]
    return concat([expand_dims(t, axis) for t in tensors], axis=axis)


def _is_basic_index(index) -> bool:
    items = index if isinstance(index, tuple) else (index,)
    for item in items:
        if item is None or item is Ellipsis or isinstance(item, (slice, int, np.integer)):
            continue
        return False
    return True


def getitem(a, index) -> Tensor:
    a = as_tensor(a)
    if isinstance(index, Tensor):
        index = index.data.astype(np.int64)
    elif isinstance(index, tuple):
        index = tuple(i.data.astype(np.int64) if isinstance(i, Tensor) else i for i in index)
    out = a.data[index]
    basic = _is_basic_index(index)

    def backward(g):
        full = np.zeros_like(a.data)
        if basic:
            full[index] = g
        else:
            np.add.at(full, index, g)
        a._accum(full)

    return make_result(np.array(out) if not basic else out, (a,), backward, "getitem")


def pad(a, pad_width, value: float = 0.0) -> Tensor:
    a = as_tensor(a)
    pad_width = [tuple(p) for p in pad_width]
    out = np.pad(a.data, pad_width, mode="constant", constant_values=value)
    slices = tuple(slice(lo, lo + n) for (lo, _hi), n in zip(pad_width, a.shape))
    return make_result(out, (a,), lambda g: a._accum(g[slices]), "pad")


def repeat_interleave(a, repeats: int, axis: int) -> Tensor:
    a = as_tensor(a)
    axis_n = axis % a.ndim
    out = np.repeat(a.data, repeats, axis=axis_n)

    def backward(g):
        shape = list(a.shape)
        shape.insert(axis_n + 1, repeats)
        a._accum(g.reshape(shape).sum(axis=axis_n + 1))

    return make_result(out, (a,), backward, "repeat")


# ==========================================================================
# linear algebra
# ==========================================================================
def matmul(a, b) -> Tensor:
    a, b = as_tensor(a), as_tensor(b)
    if a.ndim == 1 and b.ndim == 1:
        return sum(mul(a, b))
    if a.ndim == 1:
        return squeeze(matmul(reshape(a, (1, -1)), b), axis=-2)
    if b.ndim == 1:
        return squeeze(matmul(a, reshape(b, (-1, 1))), axis=-1)
    out = a.data @ b.data

    def backward(g):
        if a.requires_grad:
            a._accum(unbroadcast(g @ np.swapaxes(b.data, -1, -2), a.shape))
        if b.requires_grad:
            b._accum(unbroadcast(np.swapaxes(a.data, -1, -2) @ g, b.shape))

    return make_result(out, (a, b), backward, "matmul")


def linear(x, weight, bias=None) -> Tensor:
    """Affine map ``x @ W + b`` with W of shape (in, out); fused backward."""
    x, weight = as_tensor(x), as_tensor(weight)
    parents = (x, weight) if bias is None else (x, weight, as_tensor(bias))
    out = x.data @ weight.data
    if bias is not None:
        out = out + parents[2].data
    d_in, d_out = weight.shape

    def backward(g):
        g2 = g.reshape(-1, d_out)
        if x.requires_grad:
            x._accum(g @ weight.data.T)
        if weight.requires_grad:
            weight._accum(x.data.reshape(-1, d_in).T @ g2)
        if bias is not None and parents[2].requires_grad:
            parents[2]._accum(g2.sum(axis=0))

    return make_result(out, parents, backward, "linear")


def solve(A, B) -> Tensor:
    """X = A^{-1} B for square A (n, n) and B (n,) or (n, k)."""
    A, B = as_tensor(A), as_tensor(B)
    X = np.linalg.solve(A.data, B.data)

    def backward(g):
        gB = np.linalg.solve(A.data.T, g)
        if B.requires_grad:
            B._accum(gB)
        if A.requires_grad:
            if X.ndim == 1:
                A._accum(-np.outer(gB, X))
            else:
                A._accum(-gB @ X.T)

    return make_result(X, (A, B), backward, "solve")


def inv(A) -> Tensor:
    A = as_tensor(A)
    Y = np.linalg.inv(A.data)
    return make_result(Y, (A,), lambda g: A._accum(-Y.T @ g @ Y.T), "inv")


def logdet(A) -> Tensor:
    """log|det A| (sign is ignored); d/dA = A^{-T}."""
    A = as_tensor(A)
    _sign, value = np.linalg.slogdet(A.data)
    return make_result(np.asarray(value, dtype=A.data.dtype), (A,),
                       lambda g: A._accum(g * np.linalg.inv(A.data).T), "logdet")


def trace(A) -> Tensor:
    A = as_tensor(A)
    n = A.shape[0]
    return make_result(np.asarray(np.trace(A.data)), (A,),
                       lambda g: A._accum(g * np.eye(n, dtype=A.data.dtype)), "trace")


# ==========================================================================
# neural network primitives
# ==========================================================================
def softmax(a, axis: int = -1) -> Tensor:
    a = as_tensor(a)
    z = a.data - a.data.max(axis=axis, keepdims=True)
    e = np.exp(z)
    out = e / e.sum(axis=axis, keepdims=True)

    def backward(g):
        a._accum(out * (g - (g * out).sum(axis=axis, keepdims=True)))

    return make_result(out, (a,), backward, "softmax")


def log_softmax(a, axis: int = -1) -> Tensor:
    a = as_tensor(a)
    z = a.data - a.data.max(axis=axis, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=axis, keepdims=True))
    out = z - lse
    soft = np.exp(out)

    def backward(g):
        a._accum(g - soft * g.sum(axis=axis, keepdims=True))

    return make_result(out, (a,), backward, "log_softmax")


def cross_entropy(logits, targets, reduction: str = "mean") -> Tensor:
    """Negative log-likelihood L_CE of integer ``targets`` under softmax(logits)."""
    logits = as_tensor(logits)
    t = np.asarray(targets.data if isinstance(targets, Tensor) else targets).astype(np.int64)
    z = logits.data - logits.data.max(axis=-1, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=-1, keepdims=True))
    logp = z - lse
    n = logp.shape[0]
    picked = logp[np.arange(n), t]
    loss = -picked.mean() if reduction == "mean" else -picked.sum()

    def backward(g):
        soft = np.exp(logp)
        soft[np.arange(n), t] -= 1.0
        scale = g / n if reduction == "mean" else g
        logits._accum(soft * scale)

    return make_result(np.asarray(loss, dtype=logits.data.dtype), (logits,), backward, "cross_entropy")


def mse_loss(pred, target, reduction: str = "mean", weight=None) -> Tensor:
    """Mean squared error; ``target`` may itself require gradients."""
    pred, target = as_tensor(pred), as_tensor(target)
    diff = pred.data - target.data
    w = None if weight is None else np.asarray(weight.data if isinstance(weight, Tensor) else weight, dtype=pred.data.dtype)
    sq = diff * diff if w is None else w * diff * diff
    count = diff.size
    value = sq.mean() if reduction == "mean" else sq.sum()

    def backward(g):
        scale = (2.0 / count) if reduction == "mean" else 2.0
        grad = g * scale * (diff if w is None else w * diff)
        if pred.requires_grad:
            pred._accum(grad)
        if target.requires_grad:
            target._accum(-grad)

    return make_result(np.asarray(value, dtype=pred.data.dtype), (pred, target), backward, "mse")


def huber_loss(pred, target, delta: float = 1.0) -> Tensor:
    pred, target = as_tensor(pred), as_tensor(target)
    diff = pred.data - target.data
    ad = np.abs(diff)
    quad = ad <= delta
    value = np.where(quad, 0.5 * diff * diff, delta * (ad - 0.5 * delta)).mean()

    def backward(g):
        grad = g * np.where(quad, diff, delta * np.sign(diff)) / diff.size
        if pred.requires_grad:
            pred._accum(grad)
        if target.requires_grad:
            target._accum(-grad)

    return make_result(np.asarray(value, dtype=pred.data.dtype), (pred, target), backward, "huber")


def layer_norm(x, gamma=None, beta=None, eps: float = 1e-5) -> Tensor:
    """Layer normalisation over the last axis with fused backward."""
    x = as_tensor(x)
    parents = [x]
    if gamma is not None:
        gamma = as_tensor(gamma)
        parents.append(gamma)
    if beta is not None:
        beta = as_tensor(beta)
        parents.append(beta)
    mu = x.data.mean(axis=-1, keepdims=True)
    xc = x.data - mu
    var_ = (xc * xc).mean(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var_ + eps)
    xhat = xc * inv_std
    out = xhat
    if gamma is not None:
        out = out * gamma.data
    if beta is not None:
        out = out + beta.data

    def backward(g):
        dxhat = g * gamma.data if gamma is not None else g
        if x.requires_grad:
            dx = inv_std * (dxhat - dxhat.mean(axis=-1, keepdims=True)
                            - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True))
            x._accum(dx)
        d = gamma.shape[-1] if gamma is not None else x.shape[-1]
        if gamma is not None and gamma.requires_grad:
            gamma._accum((g * xhat).reshape(-1, d).sum(axis=0))
        if beta is not None and beta.requires_grad:
            beta._accum(g.reshape(-1, d).sum(axis=0))

    return make_result(out, parents, backward, "layer_norm")


def dropout(x, p: float, training: bool, rng: Optional[np.random.Generator] = None) -> Tensor:
    x = as_tensor(x)
    if not training or p <= 0.0:
        return x
    rng = rng if rng is not None else np.random.default_rng()
    mask = (rng.random(x.shape) >= p).astype(x.data.dtype) / (1.0 - p)
    return make_result(x.data * mask, (x,), lambda g: x._accum(g * mask), "dropout")


# --------------------------------------------------------------------------
# convolutions via im2col / col2im
# --------------------------------------------------------------------------
def _im2col(x: np.ndarray, kh: int, kw: int, sh: int, sw: int, ph: int, pw: int):
    if ph or pw:
        x = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    n, c, h, w = x.shape
    ho = (h - kh) // sh + 1
    wo = (w - kw) // sw + 1
    windows = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(2, 3))[:, :, ::sh, ::sw]
    windows = windows[:, :, :ho, :wo]
    cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * ho * wo, c * kh * kw)
    return cols, ho, wo


def _col2im(cols: np.ndarray, shape, kh: int, kw: int, sh: int, sw: int, ph: int, pw: int, ho: int, wo: int):
    """Adjoint of :func:`_im2col`: scatter-add columns back into an image."""
    n, c, h, w = shape
    hp, wp = h + 2 * ph, w + 2 * pw
    # one contiguous transpose to (kh, kw, n, c, ho, wo) makes every slice below contiguous
    cols = np.ascontiguousarray(cols.reshape(n, ho, wo, c, kh, kw).transpose(4, 5, 0, 3, 1, 2))
    out = np.zeros((n, c, hp, wp), dtype=cols.dtype)
    for i in range(kh):
        for j in range(kw):
            out[:, :, i:i + sh * ho:sh, j:j + sw * wo:sw] += cols[i, j]
    if ph or pw:
        out = out[:, :, ph:ph + h, pw:pw + w]
    return out


def conv2d(x, weight, bias=None, stride=1, padding=0) -> Tensor:
    """2-D cross-correlation. x: (N, C, H, W), weight: (O, C, kh, kw)."""
    x, weight = as_tensor(x), as_tensor(weight)
    parents = (x, weight) if bias is None else (x, weight, as_tensor(bias))
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    o, c, kh, kw = weight.shape
    cols, ho, wo = _im2col(x.data, kh, kw, sh, sw, ph, pw)
    wmat = weight.data.reshape(o, -1)
    out = cols @ wmat.T
    if bias is not None:
        out = out + parents[2].data
    n = x.shape[0]
    out = out.reshape(n, ho, wo, o).transpose(0, 3, 1, 2)

    def backward(g):
        g2 = g.transpose(0, 2, 3, 1).reshape(-1, o)
        if weight.requires_grad:
            weight._accum((g2.T @ cols).reshape(weight.shape))
        if bias is not None and parents[2].requires_grad:
            parents[2]._accum(g2.sum(axis=0))
        if x.requires_grad:
            dcols = g2 @ wmat
            x._accum(_col2im(dcols, x.shape, kh, kw, sh, sw, ph, pw, ho, wo))

    return make_result(np.ascontiguousarray(out), parents, backward, "conv2d")


def conv_transpose2d(x, weight, bias=None, stride=1, padding=0, output_padding=0) -> Tensor:
    """Transposed convolution. x: (N, Cin, H, W), weight: (Cin, Cout, kh, kw).

    The forward map is the adjoint of :func:`conv2d` with respect to its input,
    i.e. ``col2im``; the backward map therefore uses ``im2col``.
    """
    x, weight = as_tensor(x), as_tensor(weight)
    parents = (x, weight) if bias is None else (x, weight, as_tensor(bias))
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    oph, opw = _pair(output_padding)
    n, cin, h, w = x.shape
    _cin, cout, kh, kw = weight.shape
    h_out = (h - 1) * sh - 2 * ph + kh + oph
    w_out = (w - 1) * sw - 2 * pw + kw + opw
    # full (un-cropped) canvas size
    hf = (h - 1) * sh + kh + oph
    wf = (w - 1) * sw + kw + opw
    xmat = x.data.transpose(0, 2, 3, 1).reshape(n * h * w, cin)
    wmat = weight.data.reshape(cin, cout * kh * kw)
    cols = xmat @ wmat
    canvas = _col2im(cols, (n, cout, hf, wf), kh, kw, sh, sw, 0, 0, h, w)
    out = canvas[:, :, ph:ph + h_out, pw:pw + w_out]
    if bias is not None:
        out = out + parents[2].data.reshape(1, -1, 1, 1)

    def backward(g):
        gfull = np.zeros((n, cout, hf, wf), dtype=g.dtype)
        gfull[:, :, ph:ph + h_out, pw:pw + w_out] = g
        gcols, _ho, _wo = _im2col(gfull, kh, kw, sh, sw, 0, 0)
        gcols = gcols[: n * h * w] if gcols.shape[0] != n * h * w else gcols
        if x.requires_grad:
            gx = gcols @ wmat.T
            x._accum(gx.reshape(n, h, w, cin).transpose(0, 3, 1, 2))
        if weight.requires_grad:
            weight._accum((xmat.T @ gcols).reshape(weight.shape))
        if bias is not None and parents[2].requires_grad:
            parents[2]._accum(g.sum(axis=(0, 2, 3)))

    return make_result(np.ascontiguousarray(out), parents, backward, "conv_transpose2d")


def conv1d(x, weight, bias=None, stride: int = 1, padding: int = 0) -> Tensor:
    """1-D convolution. x: (N, C, L), weight: (O, C, k)."""
    x, weight = as_tensor(x), as_tensor(weight)
    x4 = reshape(x, (x.shape[0], x.shape[1], 1, x.shape[2]))
    w4 = reshape(weight, (weight.shape[0], weight.shape[1], 1, weight.shape[2]))
    y = conv2d(x4, w4, bias, stride=(1, stride), padding=(0, padding))
    return reshape(y, (y.shape[0], y.shape[1], y.shape[3]))


def avg_pool2d(x, kernel: int) -> Tensor:
    x = as_tensor(x)
    n, c, h, w = x.shape
    k = int(kernel)
    out = x.data.reshape(n, c, h // k, k, w // k, k).mean(axis=(3, 5))

    def backward(g):
        x._accum(np.repeat(np.repeat(g, k, axis=2), k, axis=3) / (k * k))

    return make_result(out, (x,), backward, "avg_pool2d")


def max_pool2d(x, kernel: int) -> Tensor:
    x = as_tensor(x)
    n, c, h, w = x.shape
    k = int(kernel)
    blocks = x.data.reshape(n, c, h // k, k, w // k, k)
    out = blocks.max(axis=(3, 5))
    mask = blocks == out[:, :, :, None, :, None]
    counts = mask.sum(axis=(3, 5), keepdims=True)

    def backward(g):
        grad = mask * (g[:, :, :, None, :, None] / counts)
        x._accum(grad.reshape(n, c, h, w))

    return make_result(out, (x,), backward, "max_pool2d")


def upsample_nearest2d(x, scale: int) -> Tensor:
    x = as_tensor(x)
    s = int(scale)
    out = np.repeat(np.repeat(x.data, s, axis=2), s, axis=3)
    n, c, h, w = x.shape

    def backward(g):
        x._accum(g.reshape(n, c, h, s, w, s).sum(axis=(3, 5)))

    return make_result(out, (x,), backward, "upsample")


# ==========================================================================
# composite helpers
# ==========================================================================
def gru_step(x_proj, h, U, b_h) -> Tensor:
    """One GRU step given the pre-computed input projection ``x_proj`` (N, 3H).

    z = σ(x_z + h U_z + b_z), r = σ(x_r + h U_r + b_r),
    n = tanh(x_n + r ⊙ (h U_n + b_n)),  h' = (1 − z) ⊙ n + z ⊙ h.
    """
    hu = add(matmul(h, U), b_h)
    xz, xr, xn = split(x_proj, 3, axis=-1)
    hz, hr, hn = split(hu, 3, axis=-1)
    z = sigmoid(add(xz, hz))
    r = sigmoid(add(xr, hr))
    n = tanh(add(xn, mul(r, hn)))
    return add(mul(sub(1.0, z), n), mul(z, h))


def cosine_similarity(a, b, axis: int = -1, eps: float = 1e-8) -> Tensor:
    num = sum(mul(a, b), axis=axis)
    den = mul(norm(a, axis=axis, eps=eps), norm(b, axis=axis, eps=eps))
    return div(num, den)


def nmse(pred, target, eps: float = 1e-12) -> Tensor:
    """Normalised MSE: ||pred − target||² / ||target − mean(target)||² (batch-wise)."""
    target = as_tensor(target)
    centered = target.data - target.data.mean(axis=0, keepdims=True)
    denom = float((centered * centered).mean()) + eps
    return div(mse_loss(pred, target), denom)
