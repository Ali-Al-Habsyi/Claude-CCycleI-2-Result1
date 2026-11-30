"""First-order optimisers.

The documents name optimiser variation explicitly ("ADAM → RMSProp → v = 5 →
v = 3 → α = 2 → α = 4 …") as the way to *sample brains* in
DLStarSystemization; all of the common choices are therefore provided.
Updates never modify gradients in place.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np


class Optimizer:
    def __init__(self, params: Iterable, lr: float):
        self.params = [p for p in params]
        if not self.params:
            raise ValueError("optimizer received an empty parameter list")
        self.lr = float(lr)
        self.state: Dict[int, Dict[str, np.ndarray]] = {}
        self.step_count = 0

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def step(self) -> None:
        self.step_count += 1
        for p in self.params:
            if p.grad is None or not p.requires_grad:
                continue
            st = self.state.setdefault(id(p), {})
            self._update(p, p.grad, st)

    def _update(self, p, g, st) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    @property
    def name(self) -> str:
        return type(self).__name__


class SGD(Optimizer):
    def __init__(self, params, lr=1e-2, momentum=0.0, nesterov=False, weight_decay=0.0, dampening=0.0):
        super().__init__(params, lr)
        self.momentum, self.nesterov = momentum, nesterov
        self.weight_decay, self.dampening = weight_decay, dampening

    def _update(self, p, g, st):
        if self.weight_decay:
            g = g + self.weight_decay * p.data
        if self.momentum:
            buf = st.get("buf")
            buf = g.copy() if buf is None else self.momentum * buf + (1.0 - self.dampening) * g
            st["buf"] = buf
            g = g + self.momentum * buf if self.nesterov else buf
        p.data = p.data - self.lr * g


class RMSProp(Optimizer):
    def __init__(self, params, lr=1e-3, alpha=0.99, eps=1e-8, momentum=0.0, centered=False, weight_decay=0.0):
        super().__init__(params, lr)
        self.alpha, self.eps, self.momentum = alpha, eps, momentum
        self.centered, self.weight_decay = centered, weight_decay

    def _update(self, p, g, st):
        if self.weight_decay:
            g = g + self.weight_decay * p.data
        sq = st.get("sq", np.zeros_like(p.data))
        sq = self.alpha * sq + (1 - self.alpha) * g * g
        st["sq"] = sq
        denom = sq
        if self.centered:
            avg = st.get("avg", np.zeros_like(p.data))
            avg = self.alpha * avg + (1 - self.alpha) * g
            st["avg"] = avg
            denom = sq - avg * avg
        update = g / (np.sqrt(np.maximum(denom, 0.0)) + self.eps)
        if self.momentum:
            buf = st.get("buf", np.zeros_like(p.data))
            buf = self.momentum * buf + update
            st["buf"] = buf
            update = buf
        p.data = p.data - self.lr * update


class Adam(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False):
        super().__init__(params, lr)
        self.b1, self.b2 = betas
        self.eps, self.weight_decay, self.amsgrad = eps, weight_decay, amsgrad

    def _decay(self, p, g):
        return g + self.weight_decay * p.data if self.weight_decay else g

    def _update(self, p, g, st):
        g = self._decay(p, g)
        m = st.get("m", np.zeros_like(p.data))
        v = st.get("v", np.zeros_like(p.data))
        t = st.get("t", 0) + 1
        m = self.b1 * m + (1 - self.b1) * g
        v = self.b2 * v + (1 - self.b2) * g * g
        st.update(m=m, v=v, t=t)
        m_hat = m / (1 - self.b1 ** t)
        if self.amsgrad:
            vmax = np.maximum(st.get("vmax", np.zeros_like(p.data)), v)
            st["vmax"] = vmax
            v_hat = vmax / (1 - self.b2 ** t)
        else:
            v_hat = v / (1 - self.b2 ** t)
        p.data = p.data - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class AdamW(Adam):
    """Adam with decoupled weight decay."""

    def _decay(self, p, g):
        return g

    def _update(self, p, g, st):
        if self.weight_decay:
            p.data = p.data * (1.0 - self.lr * self.weight_decay)
        super()._update(p, g, st)


class Adagrad(Optimizer):
    def __init__(self, params, lr=1e-2, eps=1e-10, weight_decay=0.0):
        super().__init__(params, lr)
        self.eps, self.weight_decay = eps, weight_decay

    def _update(self, p, g, st):
        if self.weight_decay:
            g = g + self.weight_decay * p.data
        acc = st.get("acc", np.zeros_like(p.data)) + g * g
        st["acc"] = acc
        p.data = p.data - self.lr * g / (np.sqrt(acc) + self.eps)


class Lion(Optimizer):
    """Sign-momentum optimiser (Chen et al. 2023)."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, lr)
        self.b1, self.b2 = betas
        self.weight_decay = weight_decay

    def _update(self, p, g, st):
        m = st.get("m", np.zeros_like(p.data))
        update = np.sign(self.b1 * m + (1 - self.b1) * g)
        if self.weight_decay:
            update = update + self.weight_decay * p.data
        p.data = p.data - self.lr * update
        st["m"] = self.b2 * m + (1 - self.b2) * g


OPTIMIZERS = {
    "sgd": SGD, "momentum": lambda params, lr, **kw: SGD(params, lr, momentum=kw.pop("momentum", 0.9), **kw),
    "nesterov": lambda params, lr, **kw: SGD(params, lr, momentum=kw.pop("momentum", 0.9), nesterov=True, **kw),
    "rmsprop": RMSProp, "adam": Adam, "adamw": AdamW, "adagrad": Adagrad, "lion": Lion,
}


def make_optimizer(name: str, params, lr: float, **kwargs) -> Optimizer:
    key = name.lower()
    if key not in OPTIMIZERS:
        raise KeyError(f"unknown optimizer {name}; choose from {sorted(OPTIMIZERS)}")
    return OPTIMIZERS[key](params, lr, **kwargs)


def global_grad_norm(params: List) -> float:
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += float(np.sum(p.grad.astype(np.float64) ** 2))
    return float(np.sqrt(total))


def clip_grad_norm(params: List, max_norm: float) -> float:
    norm = global_grad_norm(params)
    if max_norm and norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for p in params:
            if p.grad is not None:
                p.grad = p.grad * scale
    return norm
