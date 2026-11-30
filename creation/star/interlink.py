"""Interlinks: learned NN-links between data nodes (and their variability).

"Interlink-order, Intralink-order, etc., no MAGIC-NUMBERS, but
hyperparameters."  The architecture of an interlink is a hyperparameter; six
families are provided:

* ``linear``  – an affine map (the minimal link; cf. "Consider Logistic
  regression as a substitute for DLStarSystem")
* ``mlp``     – two hidden layers with layer-norm
* ``resmlp``  – residual blocks
* ``gated``   – gated linear units (multiplicative interactions)
* ``lowrank`` – rank-r factorised layers (cheap links)
* ``cnnrnn``  – the code is read as a sequence of chunks; Conv1d + GRU (the
  documents' "CNNRNN Interlinks")
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..autodiff import functional as F
from ..nn import GRU, MLP, Conv1d, GatedLinear, Linear, LowRankLinear, Module, ResidualBlock

LINK_FAMILIES = ("linear", "mlp", "resmlp", "gated", "lowrank", "cnnrnn")


class ResMLPLink(Module):
    def __init__(self, d_in, d_out, hidden, depth=2, rng=None):
        super().__init__()
        self.inp = Linear(d_in, hidden, rng=rng)
        self.blocks = [ResidualBlock(hidden, 2 * hidden, rng=rng) for _ in range(depth)]
        self.out = Linear(hidden, d_out, rng=rng)

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return self.out(h)


class GatedLink(Module):
    def __init__(self, d_in, d_out, hidden, rng=None):
        super().__init__()
        self.g1 = GatedLinear(d_in, hidden, rng=rng)
        self.g2 = GatedLinear(hidden, hidden, rng=rng)
        self.out = Linear(hidden, d_out, rng=rng)

    def forward(self, x):
        return self.out(self.g2(self.g1(x)))


class LowRankLink(Module):
    def __init__(self, d_in, d_out, hidden, rank=8, rng=None):
        super().__init__()
        self.l1 = LowRankLinear(d_in, hidden, rank, rng=rng)
        self.l2 = LowRankLinear(hidden, d_out, rank, rng=rng)

    def forward(self, x):
        return self.l2(F.gelu(self.l1(x)))


class CNNRNNLink(Module):
    """Reads the input code as ``chunks`` time steps and applies Conv1d + GRU."""

    def __init__(self, d_in, d_out, hidden, chunks=4, channels=32, rng=None):
        super().__init__()
        self.chunks = chunks
        pad_to = int(np.ceil(d_in / chunks) * chunks)
        self.pad = pad_to - d_in
        self.step_dim = pad_to // chunks
        self.conv = Conv1d(self.step_dim, channels, 3, padding=1, rng=rng)
        g = min(64, hidden // 2)
        self.gru = GRU(channels, g, rng=rng)
        self.skip = Linear(d_in, hidden, rng=rng)
        self.out = MLP([2 * g + hidden, hidden, d_out], rng=rng)

    def forward(self, x):
        n = x.shape[0]
        xin = F.pad(x, ((0, 0), (0, self.pad))) if self.pad else x
        seq = F.reshape(xin, (n, self.chunks, self.step_dim))
        h = F.gelu(self.conv(F.transpose(seq, (0, 2, 1))))
        states, last = self.gru(F.transpose(h, (0, 2, 1)))
        summary = F.concat([last, F.mean(states, axis=1), F.gelu(self.skip(x))], axis=-1)
        return self.out(summary)


class LinkNet(Module):
    """A directed interlink h_src → ĥ_dst (or a fusion of several sources)."""

    def __init__(self, family: str, d_in: int, d_out: int, hidden: int = 256, rng: Optional[np.random.Generator] = None,
                 rank: int = 8, dropout: float = 0.0):
        super().__init__()
        if family not in LINK_FAMILIES:
            raise KeyError(f"unknown link family {family}")
        self.family, self.d_in, self.d_out = family, d_in, d_out
        if family == "linear":
            self.net = Linear(d_in, d_out, rng=rng)
        elif family == "mlp":
            self.net = MLP([d_in, hidden, hidden, d_out], layernorm=True, dropout=dropout, rng=rng)
        elif family == "resmlp":
            self.net = ResMLPLink(d_in, d_out, hidden, rng=rng)
        elif family == "gated":
            self.net = GatedLink(d_in, d_out, hidden, rng=rng)
        elif family == "lowrank":
            self.net = LowRankLink(d_in, d_out, hidden, rank=rank, rng=rng)
        else:
            self.net = CNNRNNLink(d_in, d_out, hidden, rng=rng)

    def forward(self, x):
        return self.net(x)


def build_link(family: str, d_in: int, d_out: int, hidden: int = 256, rng=None, **kwargs) -> LinkNet:
    return LinkNet(family, d_in, d_out, hidden=hidden, rng=rng, **kwargs)
