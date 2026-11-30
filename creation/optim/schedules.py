"""Learning-rate schedules: step -> multiplier of the base learning rate."""
from __future__ import annotations

import math
from typing import Callable


def constant(total_steps: int, **_) -> Callable[[int], float]:
    return lambda step: 1.0


def cosine(total_steps: int, min_frac: float = 0.02, **_) -> Callable[[int], float]:
    def f(step):
        progress = min(step / max(total_steps, 1), 1.0)
        return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * progress))
    return f


def warmup_cosine(total_steps: int, warmup: int = 100, min_frac: float = 0.02, **_) -> Callable[[int], float]:
    base = cosine(max(total_steps - warmup, 1), min_frac)

    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return base(step - warmup)
    return f


def exponential(total_steps: int, final_frac: float = 0.05, **_) -> Callable[[int], float]:
    gamma = final_frac ** (1.0 / max(total_steps, 1))
    return lambda step: gamma ** step


def step_decay(total_steps: int, drops: int = 3, factor: float = 0.3, **_) -> Callable[[int], float]:
    every = max(total_steps // (drops + 1), 1)
    return lambda step: factor ** (step // every)


SCHEDULES = {
    "constant": constant, "cosine": cosine, "warmup_cosine": warmup_cosine,
    "exponential": exponential, "step": step_decay,
}


def make_schedule(name: str, total_steps: int, **kwargs) -> Callable[[int], float]:
    if name not in SCHEDULES:
        raise KeyError(f"unknown schedule {name}")
    return SCHEDULES[name](total_steps, **kwargs)
