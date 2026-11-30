"""A generic mini-batch training loop with evaluation, early stopping and
best-state restoration.  Models are represented by their parameter lists so
that the same loop trains intralinks, interlinks, fusion networks, cosmos
readouts and DRL networks.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from .optimizers import clip_grad_norm, make_optimizer
from .schedules import make_schedule


@dataclass
class TrainConfig:
    steps: int = 2000
    batch_size: int = 128
    lr: float = 1e-3
    optimizer: str = "adam"
    weight_decay: float = 0.0
    schedule: str = "warmup_cosine"
    warmup: int = 100
    min_lr_frac: float = 0.02
    clip: float = 5.0
    eval_every: int = 200
    patience: int = 0
    seed: int = 0
    optimizer_kwargs: Dict[str, float] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


class BatchSampler:
    """Epoch-wise random permutation sampler."""

    def __init__(self, n: int, batch_size: int, rng: np.random.Generator):
        self.n, self.batch_size, self.rng = n, min(batch_size, n), rng
        self.perm = rng.permutation(n)
        self.pos = 0

    def next(self) -> np.ndarray:
        if self.pos + self.batch_size > self.n:
            self.perm = self.rng.permutation(self.n)
            self.pos = 0
        idx = self.perm[self.pos:self.pos + self.batch_size]
        self.pos += self.batch_size
        return idx


def train_loop(
    params: List,
    loss_fn: Callable[[np.ndarray], object],
    n_train: int,
    cfg: TrainConfig,
    eval_fn: Optional[Callable[[], float]] = None,
    restore_best: bool = True,
    verbose: bool = False,
    tag: str = "",
) -> Dict[str, list]:
    """Optimise ``params`` with mini-batches.

    ``loss_fn(idx)`` must build and return a scalar Tensor for the batch with
    row indices ``idx``.  ``eval_fn()`` returns a validation loss (float).
    """
    rng = np.random.default_rng(cfg.seed)
    params = [p for p in params if p.requires_grad]
    opt = make_optimizer(cfg.optimizer, params, cfg.lr, weight_decay=cfg.weight_decay, **cfg.optimizer_kwargs)
    sched = make_schedule(cfg.schedule, cfg.steps, warmup=cfg.warmup, min_frac=cfg.min_lr_frac)
    sampler = BatchSampler(n_train, cfg.batch_size, rng)
    history = {"step": [], "train_loss": [], "val_loss": [], "lr": [], "grad_norm": [], "time": []}
    best_val, best_state, bad_evals = np.inf, None, 0
    ema, t0 = None, time.time()
    grad_norms = []
    for step in range(cfg.steps):
        opt.lr = cfg.lr * sched(step)
        idx = sampler.next()
        loss = loss_fn(idx)
        opt.zero_grad()
        loss.backward()
        grad_norms.append(clip_grad_norm(params, cfg.clip))
        opt.step()
        value = float(loss.data)
        ema = value if ema is None else 0.98 * ema + 0.02 * value
        last = step == cfg.steps - 1
        if (step + 1) % cfg.eval_every == 0 or last:
            val = float(eval_fn()) if eval_fn is not None else float("nan")
            history["step"].append(step + 1)
            history["train_loss"].append(ema)
            history["val_loss"].append(val)
            history["lr"].append(opt.lr)
            history["grad_norm"].append(float(np.mean(grad_norms[-cfg.eval_every:])))
            history["time"].append(time.time() - t0)
            if verbose:
                print(f"[{tag}] step {step + 1:6d} train {ema:.5f} val {val:.5f} lr {opt.lr:.2e}", flush=True)
            if eval_fn is not None:
                if val < best_val - 1e-9:
                    best_val, bad_evals = val, 0
                    if restore_best:
                        best_state = [p.data.copy() for p in params]
                else:
                    bad_evals += 1
                    if cfg.patience and bad_evals >= cfg.patience:
                        break
    if restore_best and best_state is not None:
        for p, value in zip(params, best_state):
            p.data = value
    history["best_val"] = best_val if eval_fn is not None else None
    history["optimizer"] = cfg.optimizer
    return history
