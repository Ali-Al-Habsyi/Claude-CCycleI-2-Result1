"""Neural network layers built on the autodiff engine."""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from ..autodiff import functional as F
from ..autodiff.tensor import Tensor
from . import init as initializers
from .module import Module, Parameter


class Linear(Module):
    """y = x W + b with W of shape (in, out)."""

    def __init__(self, d_in: int, d_out: int, bias: bool = True, init: str = "xavier", gain: float = 1.0,
                 rng: Optional[np.random.Generator] = None):
        super().__init__()
        self.d_in, self.d_out = int(d_in), int(d_out)
        if init == "kaiming":
            w = initializers.get_rng(rng).normal(size=(d_in, d_out)) * gain * math.sqrt(2.0 / d_in)
        elif init == "orthogonal":
            w = initializers.orthogonal((d_out, d_in), gain=gain, rng=rng).T
        elif init == "normal":
            w = initializers.normal((d_in, d_out), std=gain / math.sqrt(d_in), rng=rng)
        else:
            bound = gain * math.sqrt(6.0 / (d_in + d_out))
            w = initializers.get_rng(rng).uniform(-bound, bound, size=(d_in, d_out))
        self.weight = Parameter(w)
        self.bias = Parameter(initializers.zeros((d_out,))) if bias else None

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class LowRankLinear(Module):
    """y = x U V + b, a rank-r factorisation (a cheap interlink family)."""

    def __init__(self, d_in: int, d_out: int, rank: int, rng=None):
        super().__init__()
        self.U = Parameter(initializers.get_rng(rng).normal(size=(d_in, rank)) / math.sqrt(d_in))
        self.V = Parameter(initializers.get_rng(rng).normal(size=(rank, d_out)) / math.sqrt(rank))
        self.bias = Parameter(initializers.zeros((d_out,)))

    def forward(self, x):
        return F.add(F.matmul(F.matmul(x, self.U), self.V), self.bias)


class LayerNorm(Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.gamma = Parameter(initializers.ones((d,)))
        self.beta = Parameter(initializers.zeros((d,)))
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(x, self.gamma, self.beta, self.eps)


class Dropout(Module):
    def __init__(self, p: float = 0.1, rng=None):
        super().__init__()
        self.p = float(p)
        self._frozen_rng = rng if rng is not None else np.random.default_rng(17)

    def forward(self, x):
        return F.dropout(x, self.p, self.training, self._frozen_rng)


class Activation(Module):
    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self._frozen_fn = F.activation(name)

    def forward(self, x):
        return self._frozen_fn(x)


class Flatten(Module):
    def __init__(self, start_dim: int = 1):
        super().__init__()
        self.start_dim = start_dim

    def forward(self, x):
        return F.flatten(x, self.start_dim)


class Reshape(Module):
    def __init__(self, shape: Tuple[int, ...]):
        super().__init__()
        self.shape = tuple(shape)

    def forward(self, x):
        return F.reshape(x, (x.shape[0],) + self.shape)


class MLP(Module):
    """Multi-layer perceptron with optional layer-norm, dropout and residuals."""

    def __init__(self, sizes: Sequence[int], activation: str = "gelu", out_activation: Optional[str] = None,
                 layernorm: bool = False, dropout: float = 0.0, residual: bool = False, init: str = "xavier",
                 rng=None):
        super().__init__()
        sizes = [int(s) for s in sizes]
        self.sizes = sizes
        self.layers = [Linear(a, b, init=init, rng=rng) for a, b in zip(sizes[:-1], sizes[1:])]
        self.norms = [LayerNorm(b) for b in sizes[1:-1]] if layernorm else []
        self.activation = activation
        self.out_activation = out_activation
        self.residual = residual
        self.drop = Dropout(dropout, rng=rng) if dropout > 0 else None

    def forward(self, x):
        act = F.activation(self.activation)
        n = len(self.layers)
        for i, layer in enumerate(self.layers):
            h = layer(x)
            if i < n - 1:
                if self.norms:
                    h = self.norms[i](h)
                h = act(h)
                if self.drop is not None:
                    h = self.drop(h)
                if self.residual and h.shape == x.shape:
                    h = F.add(h, x)
            x = h
        if self.out_activation is not None:
            x = F.activation(self.out_activation)(x)
        return x


class ResidualBlock(Module):
    """x + W2 σ(LN(W1 x)) — the building block of the residual interlinks."""

    def __init__(self, d: int, hidden: int, activation: str = "gelu", rng=None):
        super().__init__()
        self.norm = LayerNorm(d)
        self.fc1 = Linear(d, hidden, rng=rng)
        self.fc2 = Linear(hidden, d, rng=rng, gain=0.5)
        self.activation = activation

    def forward(self, x):
        h = F.activation(self.activation)(self.fc1(self.norm(x)))
        return F.add(x, self.fc2(h))


class GatedLinear(Module):
    """Gated linear unit: (x W_a + b_a) ⊙ σ(x W_g + b_g)."""

    def __init__(self, d_in: int, d_out: int, rng=None):
        super().__init__()
        self.value = Linear(d_in, d_out, rng=rng)
        self.gate = Linear(d_in, d_out, rng=rng)

    def forward(self, x):
        return F.mul(self.value(x), F.sigmoid(self.gate(x)))


class Conv2d(Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, stride: int = 1, padding: int = 0, rng=None):
        super().__init__()
        fan_in = c_in * kernel * kernel
        self.weight = Parameter(initializers.get_rng(rng).normal(size=(c_out, c_in, kernel, kernel)) * math.sqrt(2.0 / fan_in))
        self.bias = Parameter(initializers.zeros((c_out,)))
        self.stride, self.padding = stride, padding
        self.kernel, self.c_in, self.c_out = kernel, c_in, c_out

    def forward(self, x):
        return F.conv2d(x, self.weight, self.bias, stride=self.stride, padding=self.padding)


class ConvTranspose2d(Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, stride: int = 1, padding: int = 0,
                 output_padding: int = 0, rng=None):
        super().__init__()
        fan_in = c_in * kernel * kernel / max(stride * stride, 1)
        self.weight = Parameter(initializers.get_rng(rng).normal(size=(c_in, c_out, kernel, kernel)) * math.sqrt(1.0 / fan_in))
        self.bias = Parameter(initializers.zeros((c_out,)))
        self.stride, self.padding, self.output_padding = stride, padding, output_padding

    def forward(self, x):
        return F.conv_transpose2d(x, self.weight, self.bias, stride=self.stride, padding=self.padding,
                                  output_padding=self.output_padding)


class Conv1d(Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, stride: int = 1, padding: int = 0, rng=None):
        super().__init__()
        fan_in = c_in * kernel
        self.weight = Parameter(initializers.get_rng(rng).normal(size=(c_out, c_in, kernel)) * math.sqrt(2.0 / fan_in))
        self.bias = Parameter(initializers.zeros((c_out,)))
        self.stride, self.padding = stride, padding

    def forward(self, x):
        return F.conv1d(x, self.weight, self.bias, stride=self.stride, padding=self.padding)


class GRU(Module):
    """Gated recurrent unit over a sequence x of shape (N, T, C).

    Input projections for all time steps are computed with one matrix product
    (``x W``); the recurrence then only multiplies the hidden state.
    Returns (all hidden states (N, T, H), final hidden state (N, H)).
    """

    def __init__(self, d_in: int, hidden: int, rng=None):
        super().__init__()
        self.hidden = int(hidden)
        bound_w = math.sqrt(6.0 / (d_in + 3 * hidden))
        r = initializers.get_rng(rng)
        self.W = Parameter(r.uniform(-bound_w, bound_w, size=(d_in, 3 * hidden)))
        self.b = Parameter(initializers.zeros((3 * hidden,)))
        U = np.concatenate([initializers.orthogonal((hidden, hidden), rng=r) for _ in range(3)], axis=1)
        self.U = Parameter(U)
        self.b_h = Parameter(initializers.zeros((3 * hidden,)))

    def forward(self, x, h0=None):
        n, t, _c = x.shape
        proj = F.linear(x, self.W, self.b)  # (N, T, 3H)
        h = h0 if h0 is not None else Tensor(np.zeros((n, self.hidden), dtype=x.data.dtype))
        outputs = []
        for step in range(t):
            h = F.gru_step(proj[:, step, :], h, self.U, self.b_h)
            outputs.append(h)
        return F.stack(outputs, axis=1), h


class CNNRNN(Module):
    """Conv1d feature extractor followed by a GRU — the document's CNNRNN cell.

    Input (N, T, C) → conv over time (stride s) → GRU → (N, H) summary that
    concatenates the last hidden state and the time-average of hidden states.
    """

    def __init__(self, c_in: int, conv_channels: int, hidden: int, kernel: int = 5, stride: int = 2, rng=None):
        super().__init__()
        self.conv = Conv1d(c_in, conv_channels, kernel, stride=stride, padding=kernel // 2, rng=rng)
        self.gru = GRU(conv_channels, hidden, rng=rng)
        self.out_dim = 2 * hidden

    def forward(self, x):
        h = F.gelu(self.conv(F.transpose(x, (0, 2, 1))))  # (N, C', T')
        seq = F.transpose(h, (0, 2, 1))  # (N, T', C')
        states, last = self.gru(seq)
        return F.concat([last, F.mean(states, axis=1)], axis=-1)
