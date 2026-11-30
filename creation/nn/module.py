"""Module / Parameter abstractions (a minimal, explicit Keras/PyTorch analogue)."""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Iterator, List, Tuple

import numpy as np

from ..autodiff.tensor import Tensor


class Parameter(Tensor):
    """A tensor that is learned; always requires gradients."""

    def __init__(self, data, name=None, dtype=None):
        super().__init__(data, requires_grad=True, dtype=dtype, name=name)


def _walk(prefix: str, value, seen: set) -> Iterator[Tuple[str, Parameter]]:
    if isinstance(value, Parameter):
        if id(value) not in seen:
            seen.add(id(value))
            yield prefix, value
    elif isinstance(value, Module):
        yield from value._named_parameters(prefix, seen)
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from _walk(f"{prefix}.{i}", item, seen)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _walk(f"{prefix}.{key}", item, seen)


def _walk_modules(value) -> Iterator["Module"]:
    if isinstance(value, Module):
        yield value
        for item in vars(value).values():
            yield from _walk_modules(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_modules(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _walk_modules(item)


class Module:
    """Base class.  Sub-modules and parameters are discovered automatically
    from instance attributes (including lists and dicts of them)."""

    def __init__(self):
        self.training = True

    # ----------------------------------------------------------------- call
    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    # ----------------------------------------------------------- parameters
    def _named_parameters(self, prefix: str, seen: set) -> Iterator[Tuple[str, Parameter]]:
        for name, value in vars(self).items():
            if name.startswith("_frozen"):
                continue
            full = f"{prefix}.{name}" if prefix else name
            yield from _walk(full, value, seen)

    def named_parameters(self) -> List[Tuple[str, Parameter]]:
        return list(self._named_parameters("", set()))

    def parameters(self) -> List[Parameter]:
        return [p for _, p in self.named_parameters()]

    def modules(self) -> List["Module"]:
        seen, result = set(), []
        for m in _walk_modules(self):
            if id(m) not in seen:
                seen.add(id(m))
                result.append(m)
        return result

    def num_parameters(self) -> int:
        return int(sum(p.data.size for p in self.parameters()))

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    # ---------------------------------------------------------------- modes
    def train(self, mode: bool = True) -> "Module":
        for m in self.modules():
            m.training = mode
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def freeze(self) -> "Module":
        for p in self.parameters():
            p.requires_grad = False
        return self

    def unfreeze(self) -> "Module":
        for p in self.parameters():
            p.requires_grad = True
        return self

    # ---------------------------------------------------------- persistence
    def state_dict(self) -> "OrderedDict[str, np.ndarray]":
        return OrderedDict((name, p.data.copy()) for name, p in self.named_parameters())

    def load_state_dict(self, state: Dict[str, np.ndarray], strict: bool = True) -> None:
        own = dict(self.named_parameters())
        if strict:
            missing = set(own) - set(state)
            unexpected = set(state) - set(own)
            if missing or unexpected:
                raise KeyError(f"state mismatch: missing={sorted(missing)[:5]} unexpected={sorted(unexpected)[:5]}")
        for name, value in state.items():
            if name in own:
                if own[name].data.shape != np.shape(value):
                    raise ValueError(f"shape mismatch for {name}: {own[name].data.shape} vs {np.shape(value)}")
                own[name].data = np.array(value, dtype=own[name].data.dtype)

    def save(self, path: str) -> None:
        np.savez_compressed(path, **{k.replace(".", "__"): v for k, v in self.state_dict().items()})

    def load(self, path: str) -> None:
        with np.load(path) as data:
            self.load_state_dict({k.replace("__", "."): data[k] for k in data.files})

    def __repr__(self) -> str:
        return f"{type(self).__name__}(params={self.num_parameters()})"


class Sequential(Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def __getitem__(self, i):
        return self.layers[i]

    def __len__(self):
        return len(self.layers)


class ModuleDict(Module):
    def __init__(self, modules=None):
        super().__init__()
        self.items_ = dict(modules or {})

    def __getitem__(self, key):
        return self.items_[key]

    def __setitem__(self, key, module):
        self.items_[key] = module

    def __contains__(self, key):
        return key in self.items_

    def keys(self):
        return self.items_.keys()

    def values(self):
        return self.items_.values()

    def items(self):
        return self.items_.items()

    def __len__(self):
        return len(self.items_)
