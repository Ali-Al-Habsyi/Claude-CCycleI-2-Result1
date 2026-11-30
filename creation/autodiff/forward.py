"""Forward-mode automatic differentiation with dual numbers.

A :class:`Dual` carries a value ``v`` and a tangent ``t = dv/dε`` along one
direction in parameter space.  Forward mode is what the document calls
*InnerConvergence*: tangents dx/dM are propagated *together with* the states
and iterated until they converge.  It is used to cross-check the reverse-mode
(adjoint) derivatives of the DLCosmos.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


class Dual:
    __slots__ = ("v", "t")
    __array_priority__ = 1000.0

    def __init__(self, value, tangent=None):
        self.v = np.asarray(value, dtype=np.float64)
        self.t = np.zeros_like(self.v) if tangent is None else np.asarray(tangent, dtype=np.float64)

    # ----------------------------------------------------------- arithmetic
    @staticmethod
    def lift(x) -> "Dual":
        return x if isinstance(x, Dual) else Dual(x)

    def __add__(self, other):
        o = Dual.lift(other)
        return Dual(self.v + o.v, self.t + o.t)

    __radd__ = __add__

    def __sub__(self, other):
        o = Dual.lift(other)
        return Dual(self.v - o.v, self.t - o.t)

    def __rsub__(self, other):
        o = Dual.lift(other)
        return Dual(o.v - self.v, o.t - self.t)

    def __mul__(self, other):
        o = Dual.lift(other)
        return Dual(self.v * o.v, self.t * o.v + self.v * o.t)

    __rmul__ = __mul__

    def __truediv__(self, other):
        o = Dual.lift(other)
        return Dual(self.v / o.v, (self.t * o.v - self.v * o.t) / (o.v * o.v))

    def __neg__(self):
        return Dual(-self.v, -self.t)

    def __matmul__(self, other):
        o = Dual.lift(other)
        return Dual(self.v @ o.v, self.t @ o.v + self.v @ o.t)

    def __rmatmul__(self, other):
        o = Dual.lift(other)
        return Dual(o.v @ self.v, o.t @ self.v + o.v @ self.t)

    def __getitem__(self, idx):
        return Dual(self.v[idx], self.t[idx])

    @property
    def T(self):
        return Dual(self.v.T, self.t.T)

    @property
    def shape(self):
        return self.v.shape

    def sum(self, axis=None):
        return Dual(self.v.sum(axis=axis), self.t.sum(axis=axis))

    def __repr__(self):
        return f"Dual(shape={self.v.shape})"


# ----------------------------------------------------------------- functions
def tanh(x: Dual) -> Dual:
    y = np.tanh(x.v)
    return Dual(y, (1.0 - y * y) * x.t)


def sigmoid(x: Dual) -> Dual:
    y = 0.5 * (1.0 + np.tanh(0.5 * x.v))
    return Dual(y, y * (1.0 - y) * x.t)


def relu(x: Dual) -> Dual:
    m = x.v > 0
    return Dual(x.v * m, x.t * m)


def exp(x: Dual) -> Dual:
    y = np.exp(x.v)
    return Dual(y, y * x.t)


def log(x: Dual) -> Dual:
    return Dual(np.log(x.v), x.t / x.v)


def identity(x: Dual) -> Dual:
    return x


def concat(items: Sequence[Dual], axis: int = -1) -> Dual:
    return Dual(np.concatenate([d.v for d in items], axis=axis), np.concatenate([d.t for d in items], axis=axis))


def square_norm(x: Dual) -> Dual:
    return Dual(np.sum(x.v * x.v), 2.0 * np.sum(x.v * x.t))


ACTIVATIONS = {"tanh": tanh, "sigmoid": sigmoid, "relu": relu, "identity": identity, "linear": identity}


def directional_derivative(fn, params: Iterable[np.ndarray], directions: Iterable[np.ndarray]) -> float:
    """Evaluate d/dε fn(params + ε·directions) at ε = 0 with dual numbers.

    ``fn`` receives a list of :class:`Dual` parameters and must return a
    scalar :class:`Dual`.
    """
    duals = [Dual(p, d) for p, d in zip(params, directions)]
    out = fn(duals)
    return float(np.asarray(out.t).sum())
