"""Intralinks: the networks *inside* a data-node vertex.

"The links in every intralink-vertex are the datasets": each data node D_i is
represented by an autoencoder that maps its raw (order −1) observation to an
order-0 latent code h_i and back.  The architecture follows the modality, as
the documents prescribe (CNN for vision/sound images, CNN-RNN for temporal
signals, dense networks for numeric arrays):

* image / spectrogram : Conv2d encoder + ConvTranspose2d decoder
* timeseries          : Conv1d → GRU encoder (CNNRNN) + MLP decoder
* vector / graph      : MLP encoder + MLP decoder
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

import numpy as np

from ..autodiff import Tensor, no_grad
from ..autodiff import functional as F
from ..nn import CNNRNN, MLP, Conv2d, ConvTranspose2d, Linear, Module
from ..optim import TrainConfig, train_loop


@dataclass
class IntralinkConfig:
    latent_dim: int = 16
    width: int = 256
    channels: int = 32
    rnn_hidden: int = 64
    latent_noise: float = 0.05
    input_noise: float = 0.0
    arch: str = "auto"  # auto | cnn | mlp | cnnrnn

    def to_dict(self):
        return asdict(self)


class ConvEncoder(Module):
    def __init__(self, shape, latent_dim, channels=32, width=256, rng=None):
        super().__init__()
        h, w = shape
        c = channels
        self.c1 = Conv2d(1, c, 4, stride=2, padding=1, rng=rng)
        self.c2 = Conv2d(c, 2 * c, 4, stride=2, padding=1, rng=rng)
        self.c3 = Conv2d(2 * c, 2 * c, 4, stride=2, padding=1, rng=rng)
        self.flat_dim = 2 * c * (h // 8) * (w // 8)
        self.head = MLP([self.flat_dim, width, latent_dim], rng=rng)
        self.shape = shape

    def forward(self, x):
        n = x.shape[0]
        h = F.reshape(x, (n, 1) + tuple(self.shape))
        h = F.leaky_relu(self.c1(h), 0.1)
        h = F.leaky_relu(self.c2(h), 0.1)
        h = F.leaky_relu(self.c3(h), 0.1)
        return self.head(F.reshape(h, (n, self.flat_dim)))


class ConvDecoder(Module):
    def __init__(self, shape, latent_dim, channels=32, width=256, rng=None):
        super().__init__()
        h, w = shape
        c = channels
        self.base = (2 * c, h // 8, w // 8)
        self.head = MLP([latent_dim, width, int(np.prod(self.base))], out_activation="gelu", rng=rng)
        self.d1 = ConvTranspose2d(2 * c, 2 * c, 4, stride=2, padding=1, rng=rng)
        self.d2 = ConvTranspose2d(2 * c, c, 4, stride=2, padding=1, rng=rng)
        self.d3 = ConvTranspose2d(c, 1, 4, stride=2, padding=1, rng=rng)
        self.shape = shape

    def forward(self, code):
        n = code.shape[0]
        h = F.reshape(self.head(code), (n,) + self.base)
        h = F.leaky_relu(self.d1(h), 0.1)
        h = F.leaky_relu(self.d2(h), 0.1)
        h = self.d3(h)
        return F.reshape(h, (n, int(np.prod(self.shape))))


class SequenceEncoder(Module):
    """CNNRNN encoder for (T, C) signals.

    A Conv1d (stride 2) extracts local temporal features, a GRU integrates
    them over time; the head sees the GRU summary (last + mean state) and,
    through a skip path, the flattened convolutional features.
    """

    def __init__(self, shape, latent_dim, channels=32, hidden=64, width=256, rng=None):
        super().__init__()
        self.shape = tuple(shape)
        self.core = CNNRNN(shape[1], channels, hidden, kernel=5, stride=2, rng=rng)
        self.flat_dim = channels * ((shape[0] + 1) // 2)
        self.head = MLP([self.core.out_dim + self.flat_dim, width, latent_dim], rng=rng)

    def forward(self, x):
        n = x.shape[0]
        seq = F.reshape(x, (n,) + self.shape)
        conv = F.gelu(self.core.conv(F.transpose(seq, (0, 2, 1))))  # (N, C', T')
        states, last = self.core.gru(F.transpose(conv, (0, 2, 1)))
        summary = F.concat([last, F.mean(states, axis=1), F.reshape(conv, (n, self.flat_dim))], axis=-1)
        return self.head(summary)


class DenseEncoder(Module):
    def __init__(self, dim, latent_dim, width=256, rng=None):
        super().__init__()
        self.net = MLP([dim, 2 * width, width, latent_dim], layernorm=True, rng=rng)

    def forward(self, x):
        return self.net(x)


class DenseDecoder(Module):
    def __init__(self, dim, latent_dim, width=256, rng=None):
        super().__init__()
        self.net = MLP([latent_dim, width, 2 * width, dim], layernorm=True, rng=rng)

    def forward(self, code):
        return self.net(code)


class Intralink(Module):
    """Autoencoder of one data node: encode (order −1 → 0) and decode (0 → −1)."""

    def __init__(self, name: str, modality: str, shape, cfg: IntralinkConfig, rng=None):
        super().__init__()
        self.name, self.modality, self.shape = name, modality, tuple(shape)
        self.cfg = cfg
        self.dim = int(np.prod(shape))
        arch = cfg.arch
        if arch == "auto":
            arch = {"image": "cnn", "spectrogram": "cnn", "timeseries": "cnnrnn"}.get(modality, "mlp")
        self.arch = arch
        if arch == "cnn":
            self.encoder = ConvEncoder(shape, cfg.latent_dim, cfg.channels, cfg.width, rng=rng)
            self.decoder = ConvDecoder(shape, cfg.latent_dim, cfg.channels, cfg.width, rng=rng)
        elif arch == "cnnrnn":
            self.encoder = SequenceEncoder(shape, cfg.latent_dim, cfg.channels, cfg.rnn_hidden, rng=rng)
            self.decoder = DenseDecoder(self.dim, cfg.latent_dim, cfg.width, rng=rng)
        else:
            self.encoder = DenseEncoder(self.dim, cfg.latent_dim, cfg.width, rng=rng)
            self.decoder = DenseDecoder(self.dim, cfg.latent_dim, cfg.width, rng=rng)
        self._frozen_rng = np.random.default_rng(abs(hash(name)) % (2 ** 31))

    def encode(self, x):
        return self.encoder(x)

    def decode(self, code):
        return self.decoder(code)

    def forward(self, x):
        return self.decode(self.encode(x))

    # ------------------------------------------------------------ utilities
    def encode_array(self, x: np.ndarray, batch: int = 512) -> np.ndarray:
        self.eval()
        out = []
        with no_grad():
            for i in range(0, len(x), batch):
                out.append(self.encode(Tensor(x[i:i + batch])).data)
        self.train()
        return np.concatenate(out).astype(np.float32)

    def decode_array(self, h: np.ndarray, batch: int = 512) -> np.ndarray:
        self.eval()
        out = []
        with no_grad():
            for i in range(0, len(h), batch):
                out.append(self.decode(Tensor(h[i:i + batch])).data)
        self.train()
        return np.concatenate(out).astype(np.float32)

    def reconstruction_loss(self, x: np.ndarray):
        xt = Tensor(x)
        inp = xt
        if self.cfg.input_noise > 0:
            inp = Tensor(x + self.cfg.input_noise * self._frozen_rng.normal(size=x.shape).astype(x.dtype))
        code = self.encode(inp)
        if self.cfg.latent_noise > 0:
            noise = self.cfg.latent_noise * self._frozen_rng.normal(size=code.shape).astype(code.data.dtype)
            code = F.add(code, Tensor(noise))
        return F.mse_loss(self.decode(code), xt)


def train_intralink(link: Intralink, x_train: np.ndarray, x_val: np.ndarray, cfg: TrainConfig,
                    verbose: bool = False) -> Dict[str, list]:
    """Train an intralink autoencoder; returns the training history (val = NMSE)."""
    val_den = float(np.mean(np.sum(x_val.astype(np.float64) ** 2, axis=1)))

    def loss_fn(idx):
        return link.reconstruction_loss(x_train[idx])

    def eval_fn():
        rec = link.decode_array(link.encode_array(x_val))
        return float(np.mean(np.sum((rec - x_val) ** 2, axis=1)) / val_den)

    return train_loop(link.parameters(), loss_fn, len(x_train), cfg, eval_fn, verbose=verbose, tag=link.name)
