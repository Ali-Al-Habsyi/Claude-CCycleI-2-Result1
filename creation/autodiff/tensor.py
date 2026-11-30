"""Reverse-mode automatic differentiation on top of numpy.

The source documents ask for "all derivatives for SGD-backpropagation training"
and state that "one custom backpropagation is readily formulated".  This module
is that custom backpropagation: a small but complete tape-free autodiff engine.
Every operation records a closure that maps the upstream gradient to the
gradients of its parents; :meth:`Tensor.backward` walks the graph in reverse
topological order.

Design rules (kept deliberately strict so that gradients are never aliased):

* gradients are never modified in place; accumulation always allocates,
* non-leaf gradients are released after they have been propagated,
* ``retain_graph=True`` keeps the closures so that the same graph can be
  back-propagated several times with different upstream gradients (this is
  what the adjoint fixed-point iteration of the DLCosmos needs).
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

_STATE = {"grad_enabled": True, "dtype": np.float32}


# --------------------------------------------------------------------------
# global switches
# --------------------------------------------------------------------------
def set_default_dtype(dtype) -> None:
    """Set the floating point type used for new tensors (float32 or float64)."""
    _STATE["dtype"] = np.dtype(dtype).type


def get_default_dtype():
    return _STATE["dtype"]


@contextmanager
def default_dtype(dtype):
    """Temporarily change the default dtype (used by gradient checks)."""
    previous = _STATE["dtype"]
    _STATE["dtype"] = np.dtype(dtype).type
    try:
        yield
    finally:
        _STATE["dtype"] = previous


def is_grad_enabled() -> bool:
    return _STATE["grad_enabled"]


@contextmanager
def no_grad():
    """Disable graph construction inside the block (inference / evaluation)."""
    previous = _STATE["grad_enabled"]
    _STATE["grad_enabled"] = False
    try:
        yield
    finally:
        _STATE["grad_enabled"] = previous


@contextmanager
def enable_grad():
    previous = _STATE["grad_enabled"]
    _STATE["grad_enabled"] = True
    try:
        yield
    finally:
        _STATE["grad_enabled"] = previous


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def unbroadcast(grad: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Sum ``grad`` over the axes that were created by numpy broadcasting."""
    shape = tuple(shape)
    if grad.shape == shape:
        return grad
    ndiff = grad.ndim - len(shape)
    if ndiff > 0:
        grad = grad.sum(axis=tuple(range(ndiff)))
    axes = tuple(i for i, s in enumerate(shape) if s == 1 and grad.shape[i] != 1)
    if axes:
        grad = grad.sum(axis=axes, keepdims=True)
    return grad.reshape(shape)


def _topological_order(root: "Tensor") -> list:
    """Iterative post-order DFS over parents that require gradients."""
    order = []
    visited = set()
    stack = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
            continue
        if id(node) in visited:
            continue
        visited.add(id(node))
        stack.append((node, True))
        for parent in node._parents:
            if parent.requires_grad and id(parent) not in visited:
                stack.append((parent, False))
    return order


# --------------------------------------------------------------------------
# the tensor
# --------------------------------------------------------------------------
class Tensor:
    """An n-dimensional array that remembers how it was computed."""

    __array_priority__ = 1000.0
    __slots__ = ("data", "grad", "requires_grad", "_backward", "_parents", "_op", "name", "retain_grad")

    def __init__(self, data, requires_grad: bool = False, dtype=None, name: Optional[str] = None):
        if isinstance(data, Tensor):
            data = data.data
        self.data = np.asarray(data, dtype=dtype if dtype is not None else _STATE["dtype"])
        self.grad = None
        self.requires_grad = bool(requires_grad)
        self._backward = None
        self._parents = ()
        self._op = "leaf"
        self.name = name
        self.retain_grad = False

    # ------------------------------------------------------------------ meta
    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def is_leaf(self) -> bool:
        return self._backward is None

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        flag = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor(shape={self.shape}, dtype={self.dtype}{flag}, op={self._op})"

    def numpy(self) -> np.ndarray:
        return self.data

    def item(self) -> float:
        return float(self.data.reshape(-1)[0]) if self.data.size == 1 else float(self.data)

    def detach(self) -> "Tensor":
        return Tensor(self.data, requires_grad=False)

    def requires_grad_(self, flag: bool = True) -> "Tensor":
        self.requires_grad = bool(flag)
        return self

    def zero_grad(self) -> None:
        self.grad = None

    # -------------------------------------------------------------- autodiff
    def _accum(self, g: np.ndarray) -> None:
        if g.shape != self.data.shape:
            g = unbroadcast(g, self.data.shape)
        if g.dtype != self.data.dtype:
            g = g.astype(self.data.dtype)
        if self.grad is None:
            self.grad = g if g.flags.writeable else np.array(g)
        else:
            self.grad = self.grad + g

    def backward(self, grad=None, retain_graph: bool = False) -> None:
        """Back-propagate ``grad`` (default: 1 for scalars) through the graph."""
        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require grad")
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("grad must be given for non-scalar outputs")
            grad = np.ones_like(self.data)
        else:
            grad = np.asarray(grad.data if isinstance(grad, Tensor) else grad, dtype=self.data.dtype)
            if grad.shape != self.data.shape:
                grad = np.broadcast_to(grad, self.data.shape).copy()
        order = _topological_order(self)
        self._accum(grad)
        for node in reversed(order):
            if node._backward is None:
                continue
            g = node.grad
            if g is not None:
                node._backward(g)
            if not node.retain_grad:
                node.grad = None
            if not retain_graph:
                node._backward = None
                node._parents = ()

    # -------------------------------------------------------------- operators
    def __add__(self, other):
        from . import functional as F
        return F.add(self, other)

    def __radd__(self, other):
        from . import functional as F
        return F.add(other, self)

    def __sub__(self, other):
        from . import functional as F
        return F.sub(self, other)

    def __rsub__(self, other):
        from . import functional as F
        return F.sub(other, self)

    def __mul__(self, other):
        from . import functional as F
        return F.mul(self, other)

    def __rmul__(self, other):
        from . import functional as F
        return F.mul(other, self)

    def __truediv__(self, other):
        from . import functional as F
        return F.div(self, other)

    def __rtruediv__(self, other):
        from . import functional as F
        return F.div(other, self)

    def __neg__(self):
        from . import functional as F
        return F.neg(self)

    def __pow__(self, exponent):
        from . import functional as F
        return F.power(self, exponent)

    def __matmul__(self, other):
        from . import functional as F
        return F.matmul(self, other)

    def __rmatmul__(self, other):
        from . import functional as F
        return F.matmul(other, self)

    def __getitem__(self, index):
        from . import functional as F
        return F.getitem(self, index)

    # comparisons return plain numpy masks (not differentiable)
    def __gt__(self, other):
        return self.data > (other.data if isinstance(other, Tensor) else other)

    def __lt__(self, other):
        return self.data < (other.data if isinstance(other, Tensor) else other)

    def __ge__(self, other):
        return self.data >= (other.data if isinstance(other, Tensor) else other)

    def __le__(self, other):
        return self.data <= (other.data if isinstance(other, Tensor) else other)

    # --------------------------------------------------------------- methods
    def sum(self, axis=None, keepdims=False):
        from . import functional as F
        return F.sum(self, axis=axis, keepdims=keepdims)

    def mean(self, axis=None, keepdims=False):
        from . import functional as F
        return F.mean(self, axis=axis, keepdims=keepdims)

    def max(self, axis=None, keepdims=False):
        from . import functional as F
        return F.max(self, axis=axis, keepdims=keepdims)

    def var(self, axis=None, keepdims=False):
        from . import functional as F
        return F.var(self, axis=axis, keepdims=keepdims)

    def reshape(self, *shape):
        from . import functional as F
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return F.reshape(self, shape)

    def transpose(self, *axes):
        from . import functional as F
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        return F.transpose(self, axes if axes else None)

    @property
    def T(self):
        from . import functional as F
        return F.transpose(self, None)

    def exp(self):
        from . import functional as F
        return F.exp(self)

    def log(self):
        from . import functional as F
        return F.log(self)

    def tanh(self):
        from . import functional as F
        return F.tanh(self)

    def sigmoid(self):
        from . import functional as F
        return F.sigmoid(self)

    def relu(self):
        from . import functional as F
        return F.relu(self)

    def sqrt(self):
        from . import functional as F
        return F.sqrt(self)

    def abs(self):
        from . import functional as F
        return F.abs(self)

    def flatten(self, start_dim: int = 1):
        from . import functional as F
        return F.flatten(self, start_dim)


def as_tensor(x) -> Tensor:
    """Wrap constants as non-differentiable tensors (in the default dtype)."""
    if isinstance(x, Tensor):
        return x
    return Tensor(x, requires_grad=False)


def make_result(data: np.ndarray, parents: Sequence[Tensor], backward, op: str) -> Tensor:
    """Create the output tensor of an operation and attach its backward rule."""
    out = Tensor.__new__(Tensor)
    out.data = data
    out.grad = None
    out.name = None
    out.retain_grad = False
    out._op = op
    if _STATE["grad_enabled"] and any(p.requires_grad for p in parents):
        out.requires_grad = True
        out._parents = tuple(parents)
        out._backward = backward
    else:
        out.requires_grad = False
        out._parents = ()
        out._backward = None
    return out


def parameters_to_vector(params: Iterable[Tensor]) -> np.ndarray:
    return np.concatenate([p.data.reshape(-1) for p in params])


def vector_to_parameters(vec: np.ndarray, params: Iterable[Tensor]) -> None:
    offset = 0
    for p in params:
        n = p.data.size
        p.data = vec[offset:offset + n].reshape(p.data.shape).astype(p.data.dtype)
        offset += n
