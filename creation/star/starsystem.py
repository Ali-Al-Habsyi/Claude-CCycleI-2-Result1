"""DLStarSystem: inference of a target data node D_T from the other nodes.

Pipeline (the documents' "D1 ← D5, D1 ← (D2, D3), …, D1 ← (D2, D3, D4, D5)"):

    D_i --intralink encoder--> h_i --interlink / fusion--> ĥ_T --intralink decoder--> D̂_T

* :class:`CodeBank`     – standardised order-0 codes of every node and split
* :meth:`DLStarSystem.train_link`      – a directed interlink D_i → D_j
* :meth:`DLStarSystem.pairwise`        – the full directed predictability matrix
* :meth:`DLStarSystem.train_subset`    – combinatoric integration D_T ← S
* :meth:`DLStarSystem.path_codes`      – multi-hop inference D_a → D_b → … → D_T
* :class:`MaskedFusion`                – one network amortised over all subsets
                                          (scales to any node count)
* :meth:`DLStarSystem.finetune_end_to_end` – fusion + target decoder trained on
                                          the data-space loss
"""
from __future__ import annotations

import copy
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..analysis.param_audit import audit
from ..autodiff import Tensor, no_grad
from ..autodiff import functional as F
from ..nn import MLP, Module
from ..optim import TrainConfig, train_loop
from .interlink import LinkNet


def _nmse(pred: np.ndarray, target: np.ndarray) -> float:
    """NMSE relative to the variance around the (train) mean of standardised codes (= 0)."""
    return float(np.sum((pred.astype(np.float64) - target) ** 2) / np.sum(target.astype(np.float64) ** 2))


class CodeBank:
    """Standardised latent codes h_i (zero mean, unit variance per dimension)."""

    def __init__(self, codes: Dict[str, Dict[str, np.ndarray]], n_raw: Optional[int] = None):
        """``n_raw``: number of leading 'train' rows that are aligned with raw data
        (the remaining rows are extra simulated samples stored only as codes)."""
        self.names = list(codes)
        self.n_raw = n_raw if n_raw is not None else len(next(iter(codes.values()))["train"])
        self.mean = {n: codes[n]["train"].mean(0) for n in codes}
        self.std = {n: codes[n]["train"].std(0) + 1e-6 for n in codes}
        self.codes = {n: {s: ((codes[n][s] - self.mean[n]) / self.std[n]).astype(np.float32) for s in codes[n]}
                      for n in codes}

    def get(self, name: str, split: str) -> np.ndarray:
        return self.codes[name][split]

    def stack(self, names: Sequence[str], split: str) -> np.ndarray:
        return np.concatenate([self.codes[n][split] for n in names], axis=1)

    def raw(self, name: str, std_codes: np.ndarray) -> np.ndarray:
        return (std_codes * self.std[name] + self.mean[name]).astype(np.float32)

    def dim(self, name: str) -> int:
        return self.codes[name]["train"].shape[1]


class MaskedFusion(Module):
    """ĥ_T = f( ⊕_i m_i h_i ⊕ m ) for any subset mask m over the source nodes."""

    def __init__(self, n_sources: int, d_code: int, d_out: int, hidden: int = 512, depth: int = 3, rng=None):
        super().__init__()
        self.n_sources, self.d_code = n_sources, d_code
        sizes = [n_sources * (d_code + 1)] + [hidden] * depth + [d_out]
        self.net = MLP(sizes, layernorm=True, rng=rng)

    def forward(self, codes: np.ndarray, mask: np.ndarray):
        n = codes.shape[0]
        masked = codes.reshape(n, self.n_sources, self.d_code) * mask[:, :, None]
        x = np.concatenate([masked.reshape(n, -1), mask], axis=1).astype(np.float32)
        return self.net(Tensor(x))


class DLStarSystem:
    def __init__(self, data, intralinks: Dict[str, Module], codes: CodeBank, hidden: int = 256, seed: int = 0):
        self.data = data
        self.intralinks = intralinks
        self.codes = codes
        self.names = list(codes.names)
        self.hidden = hidden
        self.seed = seed
        self.links: Dict[Tuple[str, str, str], LinkNet] = {}

    # ------------------------------------------------------------- decoding
    def decode(self, target: str, std_codes: np.ndarray, decoder: Optional[Module] = None) -> np.ndarray:
        raw = self.codes.raw(target, std_codes)
        if decoder is None:
            return self.intralinks[target].decode_array(raw)
        out = []
        decoder.eval()
        with no_grad():
            for i in range(0, len(raw), 512):
                out.append(decoder(Tensor(raw[i:i + 512])).data)
        decoder.train()
        return np.concatenate(out)

    def data_nmse(self, target: str, std_codes: np.ndarray, split: str = "test", decoder=None) -> float:
        return self.data.nmse(target, self.decode(target, std_codes, decoder), split)

    # ---------------------------------------------------------------- links
    def _fit(self, model: Module, X: Dict[str, np.ndarray], Y: Dict[str, np.ndarray], cfg: TrainConfig):
        xtr, ytr, xva, yva = X["train"], Y["train"], X["val"], Y["val"]

        def loss_fn(idx):
            return F.mse_loss(model(Tensor(xtr[idx])), Tensor(ytr[idx]))

        def eval_fn():
            return _nmse(self.predict(model, xva), yva)

        return train_loop(model.parameters(), loss_fn, len(xtr), cfg, eval_fn)

    @staticmethod
    def predict(model: Module, x: np.ndarray, batch: int = 2048) -> np.ndarray:
        model.eval()
        out = []
        with no_grad():
            for i in range(0, len(x), batch):
                out.append(model(Tensor(x[i:i + batch])).data)
        model.train()
        return np.concatenate(out)

    def train_link(self, sources: Sequence[str], target: str, family: str = "mlp", cfg: Optional[TrainConfig] = None,
                   decode: bool = True, hidden: Optional[int] = None, seed: Optional[int] = None) -> Dict[str, object]:
        """Train ĥ_T = link(⊕_{s∈S} h_s) and evaluate it in latent and data space."""
        sources = list(sources)
        cfg = cfg or TrainConfig(steps=2500, lr=2e-3, batch_size=256, eval_every=250, warmup=100)
        rng = np.random.default_rng(self.seed if seed is None else seed)
        d_in = sum(self.codes.dim(s) for s in sources)
        model = LinkNet(family, d_in, self.codes.dim(target), hidden=hidden or self.hidden, rng=rng)
        X = {s: self.codes.stack(sources, s) for s in ("train", "val", "test")}
        Y = {s: self.codes.get(target, s) for s in ("train", "val", "test")}
        init_state = model.state_dict()
        t0 = time.time()
        hist = self._fit(model, X, Y, cfg)
        pred = self.predict(model, X["test"])
        pred_val = self.predict(model, X["val"])
        result = {
            "sources": sources, "target": target, "family": family, "model": model,
            "latent_nmse_test": _nmse(pred, Y["test"]), "latent_nmse_val": hist["best_val"],
            "seconds": time.time() - t0, "params": model.num_parameters(), "history": hist,
            "pred_test": pred, "pred_val": pred_val,
            "audit": audit(init_state, model.state_dict(), model=f"link:{'+'.join(sources)}->{target}:{family}"),
        }
        if decode:
            result["data_nmse_test"] = self.data_nmse(target, pred, "test")
            result["data_nmse_val"] = self.data_nmse(target, pred_val, "val")
        self.links[(tuple(sources) if len(sources) > 1 else sources[0], target, family)] = model
        return result

    def pairwise(self, family: str = "mlp", cfg: Optional[TrainConfig] = None, decode: bool = True) -> Dict[str, object]:
        """Directed predictability matrices: entry [i, j] = NMSE of D_i → D_j."""
        n = len(self.names)
        lat = np.full((n, n), np.nan)
        dat = np.full((n, n), np.nan)
        params, audits, seconds = 0, [], 0.0
        for i, src in enumerate(self.names):
            for j, dst in enumerate(self.names):
                if i == j:
                    continue
                r = self.train_link([src], dst, family, cfg, decode=decode)
                lat[i, j] = r["latent_nmse_test"]
                if decode:
                    dat[i, j] = r["data_nmse_test"]
                params += r["params"]
                audits += r["audit"]
                seconds += r["seconds"]
        return {"names": self.names, "family": family, "latent_nmse": lat, "data_nmse": dat, "params": params,
                "audit": audits, "seconds": seconds}

    # ---------------------------------------------------------------- paths
    def path_codes(self, path: Sequence[str], family: str = "mlp", split: str = "test") -> np.ndarray:
        """Compose trained single-source links along ``path`` (first → … → last)."""
        h = self.codes.get(path[0], split)
        for src, dst in zip(path[:-1], path[1:]):
            key = (src, dst, family)
            if key not in self.links:
                self.train_link([src], dst, family, decode=False)
            h = self.predict(self.links[key], h)
        return h

    # ------------------------------------------------------ masked fusion
    def train_masked_fusion(self, target: str, sources: Optional[Sequence[str]] = None, cfg: Optional[TrainConfig] = None,
                            hidden: int = 512, p_range: Tuple[float, float] = (0.2, 1.0), seed: int = 0):
        """One network for every subset of ``sources`` (random masks during training)."""
        sources = list(sources) if sources is not None else [n for n in self.names if n != target]
        d = self.codes.dim(sources[0])
        model = MaskedFusion(len(sources), d, self.codes.dim(target), hidden=hidden, rng=np.random.default_rng(seed))
        cfg = cfg or TrainConfig(steps=6000, lr=1e-3, batch_size=256, eval_every=500, warmup=200)
        X = {s: self.codes.stack(sources, s) for s in ("train", "val")}
        Y = {s: self.codes.get(target, s) for s in ("train", "val")}
        rng = np.random.default_rng(seed + 17)
        k = len(sources)
        val_mask = np.ones((len(X["val"]), k), dtype=np.float32)

        def sample_mask(n):
            p = rng.uniform(*p_range, size=(n, 1))
            m = (rng.random((n, k)) < p).astype(np.float32)
            empty = m.sum(1) == 0
            m[empty, rng.integers(0, k, size=empty.sum())] = 1.0
            return m

        def loss_fn(idx):
            return F.mse_loss(model(X["train"][idx], sample_mask(len(idx))), Tensor(Y["train"][idx]))

        def eval_fn():
            with no_grad():
                return _nmse(model(X["val"], val_mask).data, Y["val"])

        hist = train_loop(model.parameters(), loss_fn, len(X["train"]), cfg, eval_fn)
        return model, sources, hist

    def evaluate_masked(self, model: MaskedFusion, sources: Sequence[str], target: str, subset: Sequence[str],
                        split: str = "test", decode: bool = True) -> Dict[str, float]:
        x = self.codes.stack(sources, split)
        mask = np.zeros((len(x), len(sources)), dtype=np.float32)
        for s in subset:
            mask[:, list(sources).index(s)] = 1.0
        model.eval()
        with no_grad():
            pred = np.concatenate([model(x[i:i + 2048], mask[i:i + 2048]).data for i in range(0, len(x), 2048)])
        model.train()
        out = {"latent_nmse": _nmse(pred, self.codes.get(target, split))}
        if decode:
            out["data_nmse"] = self.data_nmse(target, pred, split)
        return out

    # ----------------------------------------------------- end-to-end tuning
    def finetune_end_to_end(self, target: str, sources: Sequence[str], fusion: Module, cfg: Optional[TrainConfig] = None,
                            verbose: bool = False) -> Dict[str, object]:
        """Jointly fine-tune the fusion link and a copy of the target decoder on
        the data-space loss ||D̂_T − D_T||² (encoders frozen)."""
        decoder = copy.deepcopy(self.intralinks[target].decoder)
        fusion = copy.deepcopy(fusion)
        mean = Tensor(self.codes.mean[target])
        std = Tensor(self.codes.std[target])
        X = {s: self.codes.stack(sources, s) for s in ("train", "val", "test")}
        X["train"] = X["train"][: self.codes.n_raw]
        Y = {s: self.data.flat(target, s) for s in ("train", "val", "test")}
        cfg = cfg or TrainConfig(steps=1500, lr=3e-4, batch_size=128, eval_every=250, warmup=50)

        def forward(x):
            return decoder(F.add(F.mul(fusion(Tensor(x)), std), mean))

        def predict(x):
            out = []
            decoder.eval()
            fusion.eval()
            with no_grad():
                for i in range(0, len(x), 512):
                    out.append(forward(x[i:i + 512]).data)
            decoder.train()
            fusion.train()
            return np.concatenate(out)

        def loss_fn(idx):
            return F.mse_loss(forward(X["train"][idx]), Tensor(Y["train"][idx]))

        def eval_fn():
            return self.data.nmse(target, predict(X["val"]), "val")

        before = self.data.nmse(target, predict(X["test"]), "test")
        hist = train_loop(fusion.parameters() + decoder.parameters(), loss_fn, len(X["train"]), cfg, eval_fn,
                          verbose=verbose, tag=f"e2e-{target}")
        pred = predict(X["test"])
        return {"data_nmse_before": before, "data_nmse_test": self.data.nmse(target, pred, "test"),
                "per_sample": self.data.per_sample_nmse(target, pred, "test"), "history": hist,
                "decoder": decoder, "fusion": fusion, "prediction": pred}
