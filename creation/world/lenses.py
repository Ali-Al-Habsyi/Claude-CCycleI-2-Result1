"""Lenses: deterministic, nonlinear, high-dimensional observation channels.

The documents treat every data node as the output of a *lens* ("the sense of
'lens' is highly general: … lenses can be virtual data-collectors over some
virtual DataSpace").  A lens observes the latent factor groups it can see,
u = [z_{g_1}, …, z_{g_k}, ξ], and renders an observation x = render(θ(u)).

The scene of every lens is made of *components* (objects): blobs in an
image, partials in a spectrogram, oscillators in a time series, sources on a
graph, sub-networks of a vector lens.  Each component is driven mainly by one
latent group through a fixed random two-layer tanh "parameter net"; the
other visible groups leak into it with gain ε (the *entanglement*), and one
global component (grating, trend, interaction net) depends on all groups.

* ``image``        – Gaussian blobs + an oriented grating on an H×W canvas (vision)
* ``spectrogram``  – chirps with vibrato and onset envelopes on an F×T plane (sound)
* ``timeseries``   – damped oscillators mixed into C saturating channels over T steps
* ``vector``       – sums of deep random tanh networks into D dimensions (numeric array)
* ``graph``        – heat-diffused sources on a random geometric graph with V vertices
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import expm


class ParameterNet:
    """θ(u) = tanh(A (s ⊙ u) + b) ∈ (−1, 1)^P with fixed random weights (depth 1),
    or a two-layer tanh network (depth 2).

    With depth 1 and P ≥ dim(driver) the map is injective (a full-rank linear
    map followed by a coordinate-wise monotone squashing), so every latent
    group is identifiable from the components it drives.  ``scale`` (s)
    weights the input coordinates: 1 for the driving group and the private
    factors, ε (the entanglement) for the other visible groups."""

    def __init__(self, d_in: int, n_params: int, hidden: int = 32, gain: float = 1.2, rng=None,
                 scale: Optional[np.ndarray] = None, depth: int = 1):
        rng = rng if rng is not None else np.random.default_rng(0)
        self.scale = np.ones(d_in) if scale is None else np.asarray(scale, dtype=np.float64)
        self.depth = depth
        effective = max(float(np.sum(self.scale ** 2)), 1.0)
        if depth == 1:
            self.A1 = rng.normal(size=(d_in, n_params)) * gain * math.sqrt(3.0 / effective)
            self.b1 = rng.normal(size=(n_params,)) * 0.2
        else:
            self.A1 = rng.normal(size=(d_in, hidden)) * gain / math.sqrt(effective)
            self.b1 = rng.normal(size=(hidden,)) * 0.3
            self.A2 = rng.normal(size=(hidden, n_params)) * 1.2 / math.sqrt(hidden)
            self.b2 = rng.normal(size=(n_params,)) * 0.2

    def __call__(self, u: np.ndarray) -> np.ndarray:
        h = np.tanh((u * self.scale) @ self.A1 + self.b1)
        return h if self.depth == 1 else np.tanh(h @ self.A2 + self.b2)


class StructuredParameterNet:
    """Concatenation of per-component parameter nets.

    ``components`` is a list of (n_params, driver) with driver = index of a
    visible group or ``None`` for a global component that sees all groups."""

    def __init__(self, group_dims: Sequence[int], private_dim: int, components: List[Tuple[int, Optional[int]]],
                 entanglement: float = 0.25, rng=None, hidden: int = 32, gain: float = 1.2):
        rng = rng if rng is not None else np.random.default_rng(0)
        self.offsets = np.cumsum([0] + list(group_dims))
        d_in = int(self.offsets[-1]) + private_dim
        self.nets = []
        self.sizes = []
        self.drivers = []
        for n_params, driver in components:
            scale = np.ones(d_in)
            if driver is not None:
                scale[: self.offsets[-1]] = entanglement
                scale[self.offsets[driver]:self.offsets[driver + 1]] = 1.0
            self.nets.append(ParameterNet(d_in, n_params, hidden=hidden, gain=gain, rng=rng, scale=scale))
            self.sizes.append(n_params)
            self.drivers.append(driver)

    def __call__(self, u: np.ndarray) -> np.ndarray:
        return np.concatenate([net(u) for net in self.nets], axis=1)


def _affine(t: np.ndarray, low: float, high: float) -> np.ndarray:
    """Map (−1, 1) → (low, high)."""
    return low + (high - low) * 0.5 * (t + 1.0)


class Lens:
    modality = "abstract"

    def __init__(self, group_dims: Sequence[int], private_dim: int, shape: Tuple[int, ...], entanglement: float,
                 rng: np.random.Generator):
        self.group_dims = list(group_dims)
        self.private_dim = private_dim
        self.n_groups = len(self.group_dims)
        self.d_in = int(sum(self.group_dims)) + private_dim
        self.shape = tuple(shape)
        self.entanglement = entanglement
        self.rng = rng

    @property
    def dim(self) -> int:
        return int(np.prod(self.shape))

    def driver(self, k: int) -> int:
        """Visible group driving component k (cyclic assignment)."""
        return k % self.n_groups

    def structured(self, components: List[Tuple[int, Optional[int]]]) -> StructuredParameterNet:
        return StructuredParameterNet(self.group_dims, self.private_dim, components, self.entanglement, rng=self.rng)

    def render(self, u: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def __call__(self, u: np.ndarray, chunk: int = 2048) -> np.ndarray:
        out = np.empty((len(u),) + self.shape, dtype=np.float32)
        for start in range(0, len(u), chunk):
            out[start:start + chunk] = self.render(u[start:start + chunk]).astype(np.float32)
        return out


class ImageLens(Lens):
    """Vision: one Gaussian blob per component + a global oriented grating."""

    modality = "image"

    def __init__(self, group_dims, private_dim, shape=(32, 32), entanglement=0.25, n_blobs: int = 3, rng=None):
        super().__init__(group_dims, private_dim, shape, entanglement, rng)
        self.n_blobs = n_blobs
        self.pnet = self.structured([(4, self.driver(k)) for k in range(n_blobs)] + [(4, None)])
        h, w = shape
        self.yy, self.xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")

    def render(self, u):
        p = self.pnet(u)
        k = self.n_blobs
        blobs = p[:, : 4 * k].reshape(-1, k, 4)
        band = np.arange(k)[None, :] / k  # blob k lives in its own horizontal band (identifiable objects)
        cx = _affine(blobs[:, :, 0], 0.15, 0.85)[:, :, None, None]
        cy = (band + _affine(blobs[:, :, 1], 0.07, 1.0 / k - 0.07))[:, :, None, None]
        sig = _affine(blobs[:, :, 2], 0.05, 0.1)[:, :, None, None]
        amp = _affine(blobs[:, :, 3], 0.4, 1.0)[:, :, None, None]
        g = p[:, 4 * k:]
        theta = _affine(g[:, 0], -0.5 * math.pi, 0.5 * math.pi)[:, None, None]
        freq = _affine(g[:, 1], 0.8, 2.2)[:, None, None]
        phase = _affine(g[:, 2], -math.pi, math.pi)[:, None, None]
        g_amp = _affine(g[:, 3], 0.05, 0.25)[:, None, None]
        d2 = (self.xx[None, None] - cx) ** 2 + (self.yy[None, None] - cy) ** 2
        image = (amp * np.exp(-d2 / (2.0 * sig * sig))).sum(axis=1)
        proj = self.xx[None] * np.cos(theta) + self.yy[None] * np.sin(theta)
        return image + g_amp * np.cos(2.0 * math.pi * freq * proj + phase)


class SpectrogramLens(Lens):
    """Sound: one chirping partial (vibrato, onset envelope, bandwidth) per component."""

    modality = "spectrogram"

    def __init__(self, group_dims, private_dim, shape=(32, 32), entanglement=0.25, n_components: int = 3, rng=None):
        super().__init__(group_dims, private_dim, shape, entanglement, rng)
        self.k = n_components
        self.pnet = self.structured([(8, self.driver(k)) for k in range(n_components)])
        nf, nt = shape
        self.f = np.linspace(0, 1, nf)[None, None, :, None]
        self.t = np.linspace(0, 1, nt)[None, None, None, :]

    def render(self, u):
        p = self.pnet(u).reshape(-1, self.k, 8)
        col = lambda j: p[:, :, j][:, :, None, None]  # noqa: E731
        band = (np.arange(self.k) / self.k)[None, :, None, None]  # partial k lives in frequency band k
        f0 = band + _affine(col(0), 0.1, 1.0 / self.k - 0.1)
        slope = _affine(col(1), -0.12, 0.12)
        vib_a = _affine(col(2), 0.0, 0.03)
        vib_r = _affine(col(3), 1.0, 2.5)
        tc = _affine(col(4), 0.3, 0.7)
        width = _affine(col(5), 0.3, 0.6)
        amp = _affine(col(6), 0.4, 1.0)
        bw = _affine(col(7), 0.035, 0.065)
        track = f0 + slope * (self.t - 0.5) + vib_a * np.sin(2 * math.pi * vib_r * self.t)
        envelope = np.exp(-2.0 * ((self.t - tc) / width) ** 2)
        ridge = np.exp(-((self.f - track) ** 2) / (2.0 * bw * bw))
        return (amp * envelope * ridge).sum(axis=1)


class TimeSeriesLens(Lens):
    """Multichannel time series: one damped oscillator (with its channel loadings) per component."""

    modality = "timeseries"

    def __init__(self, group_dims, private_dim, shape=(64, 8), entanglement=0.25, n_osc: int = 3,
                 freq_range=(0.6, 2.2), damp_max: float = 1.0, mix_gain: float = 0.8, rng=None):
        super().__init__(group_dims, private_dim, shape, entanglement, rng)
        self.k = n_osc
        self.band_step = (freq_range[1] - freq_range[0]) / n_osc
        self.band_width = 0.65 * self.band_step
        self.freq_range, self.damp_max, self.mix_gain = freq_range, damp_max, mix_gain
        t_len, c = shape
        self.pnet = self.structured([(3 + c, self.driver(k)) for k in range(n_osc)])
        self.t = np.linspace(0, 1, t_len)[None, :, None]

    def render(self, u):
        _t_len, c = self.shape
        p = self.pnet(u).reshape(-1, self.k, 3 + c)
        lo = self.freq_range[0] + np.arange(self.k) * self.band_step  # oscillator k: its own frequency band
        freq = (lo[None, :] + _affine(p[:, :, 0], 0.0, self.band_width))[:, None, :]
        phase = _affine(p[:, :, 1], -math.pi, math.pi)[:, None, :]
        damp = _affine(p[:, :, 2], 0.0, self.damp_max)[:, None, :]
        mix = p[:, :, 3:].transpose(0, 2, 1) * self.mix_gain  # (n, C, K)
        osc = np.sin(2 * math.pi * freq * self.t + phase) * np.exp(-damp * self.t)  # (n, T, K)
        return np.tanh(np.einsum("ntk,nck->ntc", osc, mix))


class VectorLens(Lens):
    """Numeric array: a sum of per-group deep random tanh networks (+ a weak global one)."""

    modality = "vector"

    def __init__(self, group_dims, private_dim, shape=(512,), entanglement=0.25, width: int = 128,
                 interaction: float = 0.3, rng=None):
        super().__init__(group_dims, private_dim, shape, entanglement, rng)
        d = shape[0]
        self.parts = []
        offsets = np.cumsum([0] + list(group_dims))
        for g in range(self.n_groups + 1):
            scale = np.ones(self.d_in)
            if g < self.n_groups:
                scale[: offsets[-1]] = entanglement
                scale[offsets[g]:offsets[g + 1]] = 1.0
                weight = 1.0
            else:
                weight = interaction
            eff = max(float(np.sum(scale ** 2)), 1.0)
            W1 = rng.normal(size=(self.d_in, width)) * 1.5 / math.sqrt(eff)
            b1 = rng.normal(size=(width,)) * 0.2
            W2 = rng.normal(size=(width, width)) * 1.2 / math.sqrt(width)
            b2 = rng.normal(size=(width,)) * 0.2
            W3 = rng.normal(size=(width, d)) * weight / math.sqrt(width)
            self.parts.append((scale, W1, b1, W2, b2, W3))

    def render(self, u):
        out = 0.0
        for scale, W1, b1, W2, b2, W3 in self.parts:
            h = np.tanh((u * scale) @ W1 + b1)
            out = out + np.tanh(h @ W2 + b2) @ W3
        return out


class GraphSignalLens(Lens):
    """Graph signal: one heat-diffused source per component + a global trend."""

    modality = "graph"

    def __init__(self, group_dims, private_dim, shape=(512,), entanglement=0.25, n_sources: int = 3,
                 k_neighbors: int = 8, tau: float = 1.5, rng=None):
        super().__init__(group_dims, private_dim, shape, entanglement, rng)
        v = shape[0]
        self.k = n_sources
        self.pos = rng.uniform(0, 1, size=(v, 2))
        d2 = ((self.pos[:, None, :] - self.pos[None, :, :]) ** 2).sum(-1)
        nn_idx = np.argsort(d2, axis=1)[:, 1:k_neighbors + 1]
        adj = np.zeros((v, v))
        rows = np.repeat(np.arange(v), k_neighbors)
        adj[rows, nn_idx.reshape(-1)] = 1.0
        adj = np.maximum(adj, adj.T)
        deg = adj.sum(1)
        lap = np.diag(deg) - adj
        self.heat = expm(-tau * k_neighbors * lap / deg.max())
        self.adjacency = adj
        self.pnet = self.structured([(4, self.driver(k)) for k in range(n_sources)] + [(2, None)])

    def render(self, u):
        p = self.pnet(u)
        k = self.k
        src = p[:, : 4 * k].reshape(-1, k, 4)
        strip = (np.arange(k) / k)[None, :]  # source k lives in its own vertical strip
        cx = (strip + _affine(src[:, :, 0], 0.06, 1.0 / k - 0.06))[:, :, None]
        cy = _affine(src[:, :, 1], 0.1, 0.9)[:, :, None]
        r = _affine(src[:, :, 2], 0.06, 0.12)[:, :, None]
        a = _affine(src[:, :, 3], 0.4, 1.0)[:, :, None]
        trend = p[:, 4 * k:]
        direction = _affine(trend[:, 0], -math.pi, math.pi)[:, None]
        strength = _affine(trend[:, 1], 0.0, 0.4)[:, None]
        d2 = (self.pos[None, None, :, 0] - cx) ** 2 + (self.pos[None, None, :, 1] - cy) ** 2
        sources = (a * np.exp(-d2 / (2 * r * r))).sum(axis=1)
        tr = strength * (self.pos[None, :, 0] * np.cos(direction) + self.pos[None, :, 1] * np.sin(direction))
        return (sources + tr) @ self.heat.T


LENSES = {
    "image": ImageLens,
    "spectrogram": SpectrogramLens,
    "timeseries": TimeSeriesLens,
    "vector": VectorLens,
    "graph": GraphSignalLens,
}

DEFAULT_SHAPES: Dict[str, Tuple[int, ...]] = {
    "image": (32, 32),
    "spectrogram": (32, 32),
    "timeseries": (64, 8),
    "vector": (512,),
    "graph": (512,),
}


def make_lens(modality: str, group_dims: Sequence[int], private_dim: int, shape=None, entanglement: float = 0.25,
              rng=None, **kwargs) -> Lens:
    if modality not in LENSES:
        raise KeyError(f"unknown modality {modality}")
    shape = tuple(shape) if shape is not None else DEFAULT_SHAPES[modality]
    return LENSES[modality](group_dims, private_dim, shape=shape, entanglement=entanglement, rng=rng, **kwargs)
