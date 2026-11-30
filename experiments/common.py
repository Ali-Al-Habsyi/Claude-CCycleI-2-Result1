"""Shared infrastructure of all experiments: paths, cached worlds/datasets,
cached intralinks and encoded latents, result/figure writers."""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, Optional, Sequence

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from creation.optim import TrainConfig  # noqa: E402
from creation.star.intralink import Intralink, IntralinkConfig, train_intralink  # noqa: E402
from creation.utils import load_json, save_json  # noqa: E402
from creation.world import StarData, World, WorldSpec, make_dataset  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")
ARTIFACTS = os.path.join(ROOT, "artifacts")
CACHE = os.path.join(ROOT, ".cache")
for _d in (RESULTS, FIGURES, ARTIFACTS, CACHE):
    os.makedirs(_d, exist_ok=True)

# raw splits (intralinks are trained on raw data) and the extra simulated samples that are
# only stored as order-0 codes ("for deployment by simulated oculary in virtual space,
# data-capture is near automatic")
DEFAULT_SIZES = {"n_train": 20000, "n_val": 2000, "n_test": 2000, "n_extra": 80000}

# per-modality training budgets for intralinks (steps, lr)
INTRALINK_BUDGET = {
    "image": (3000, 2e-3),
    "spectrogram": (3000, 2e-3),
    "timeseries": (5000, 2e-3),
    "vector": (6000, 1.5e-3),
    "graph": (6000, 1.5e-3),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def default_world(seed: int = 7) -> World:
    return World(WorldSpec.default5(seed=seed))


def load_data(world: World, sizes: Optional[Dict[str, int]] = None, seed: int = 0) -> StarData:
    sizes = sizes or DEFAULT_SIZES
    return make_dataset(world, sizes["n_train"], sizes["n_val"], sizes["n_test"], seed=seed, cache_dir=CACHE)


def intralink_dir(world: World) -> str:
    path = os.path.join(ARTIFACTS, "intralinks", f"{world.spec.name}_e{world.spec.entanglement}_s{world.spec.seed}")
    os.makedirs(path, exist_ok=True)
    return path


def get_intralink(world: World, data: StarData, name: str, cfg: Optional[IntralinkConfig] = None,
                  steps: Optional[int] = None, lr: Optional[float] = None, retrain: bool = False,
                  verbose: bool = True, seed: int = 0) -> Intralink:
    """Load a cached intralink or train it (and cache weights + history)."""
    cfg = cfg or IntralinkConfig()
    node = world.spec.nodes[world.node_index[name]]
    link = Intralink(name, node.modality, node.shape, cfg, rng=np.random.default_rng(seed + 101 * world.node_index[name]))
    folder = intralink_dir(world)
    wpath = os.path.join(folder, f"{name}.npz")
    hpath = os.path.join(folder, f"{name}_history.json")
    if os.path.exists(wpath) and not retrain:
        link.load(wpath)
        return link
    budget_steps, budget_lr = INTRALINK_BUDGET[node.modality]
    tcfg = TrainConfig(steps=steps or budget_steps, lr=lr or budget_lr, batch_size=128, eval_every=250,
                       warmup=200, seed=seed)
    init_state = {k: v.copy() for k, v in link.state_dict().items()}
    t0 = time.time()
    hist = train_intralink(link, data.flat(name, "train"), data.flat(name, "val"), tcfg, verbose=verbose)
    hist["train_seconds"] = time.time() - t0
    hist["config"] = cfg.to_dict()
    hist["train_config"] = tcfg.to_dict()
    hist["num_parameters"] = link.num_parameters()
    link.save(wpath)
    np.savez_compressed(os.path.join(folder, f"{name}_init.npz"),
                        **{k.replace(".", "__"): v for k, v in init_state.items()})
    save_json(hpath, hist)
    return link


def extra_codes(world: World, data: StarData, links: Dict[str, Intralink], n_extra: int, chunk: int = 8000,
                seed: int = 0) -> Dict[str, np.ndarray]:
    """Simulate ``n_extra`` further samples in chunks, encode them and keep only the codes."""
    out = {name: [] for name in links}
    for k, start in enumerate(range(0, n_extra, chunk)):
        n = min(chunk, n_extra - start)
        sample = world.sample(n, seed=10_000 + 97 * seed + k, nodes=list(links))
        for name, link in links.items():
            flat = sample["X"][name].reshape(n, -1)
            out[name].append(link.encode_array(((flat - data.mean[name]) / data.scale[name]).astype(np.float32)))
    return {name: np.concatenate(v) for name, v in out.items()}


def get_codes(world: World, data: StarData, names: Optional[Sequence[str]] = None,
              n_extra: Optional[int] = None) -> Dict[str, Dict[str, np.ndarray]]:
    """Order-0 codes h_i per node: 'train' = raw train codes followed by the extra
    simulated codes (the first ``len(raw train)`` rows align with the raw data)."""
    names = list(names) if names is not None else world.spec.names
    n_extra = DEFAULT_SIZES["n_extra"] if n_extra is None else n_extra
    folder = intralink_dir(world)
    path = os.path.join(folder, f"codes_x{n_extra}.npz")
    codes = {}
    if os.path.exists(path):
        with np.load(path) as f:
            for name in names:
                if f"{name}__train" in f.files:
                    codes[name] = {s: f[f"{name}__{s}"] for s in ("train", "val", "test")}
    missing = [n for n in names if n not in codes]
    if missing:
        links = {name: get_intralink(world, data, name) for name in missing}
        extra = extra_codes(world, data, links, n_extra) if n_extra else {n: None for n in missing}
        for name, link in links.items():
            base = {s: link.encode_array(data.flat(name, s)) for s in ("train", "val", "test")}
            if extra[name] is not None:
                base["train"] = np.concatenate([base["train"], extra[name]])
            codes[name] = base
        existing = {}
        if os.path.exists(path):
            with np.load(path) as f:
                existing = {k: f[k] for k in f.files}
        for name in codes:
            for s in ("train", "val", "test"):
                existing[f"{name}__{s}"] = codes[name][s]
        np.savez(path, **existing)
    return codes


def save_result(exp_id: str, payload: Dict) -> str:
    path = os.path.join(RESULTS, f"{exp_id}.json")
    payload = dict(payload)
    payload.setdefault("experiment", exp_id)
    payload.setdefault("timestamp", time.strftime("%Y-%m-%d %H:%M:%S"))
    save_json(path, payload)
    return path


def load_result(exp_id: str) -> Dict:
    return load_json(os.path.join(RESULTS, f"{exp_id}.json"))


def fig_path(name: str) -> str:
    return os.path.join(FIGURES, name if name.endswith(".png") else name + ".png")


# ==========================================================================
# shared system loaders and helpers
# ==========================================================================
def random32_world() -> World:
    """32 nodes with random coverage (variable node count, OOE candidate pool)."""
    return World(WorldSpec.random(32, groups_per_node=3, group_dim=1, modalities=("vector", "graph"),
                                  shapes={"vector": (256,), "graph": (256,)}, seed=32))


def cluster32_world() -> World:
    """32 nodes in 8 clusters with a hierarchical latent structure (DLClusterSystem)."""
    return World(WorldSpec.clustered(n_clusters=8, nodes_per_cluster=4, own_groups=3, group_dim=1, dim=256, seed=3))


def world_by_name(name: str) -> World:
    if name == "star5":
        return default_world()
    if name == "random32":
        return random32_world()
    if name == "cluster32":
        return cluster32_world()
    raise ValueError(name)


def load_system(name: str = "star5", n_extra: Optional[int] = None):
    """(world, data, intralinks, codes, CodeBank) of a world with trained intralinks."""
    from creation.star import CodeBank
    world = world_by_name(name)
    data = load_data(world)
    links = {n: get_intralink(world, data, n, verbose=False) for n in world.spec.names}
    codes = get_codes(world, data, n_extra=n_extra)
    bank = CodeBank(codes, n_raw=data.sizes["train"])
    return world, data, links, codes, bank


def snapshot(module) -> Dict[str, np.ndarray]:
    return {k: v.copy() for k, v in module.state_dict().items()}


def audit_module(model_name: str, module, initial: Dict[str, np.ndarray]):
    from creation.analysis import audit
    return audit(initial, module.state_dict(), model=model_name)


def intralink_audit(world: World):
    """Audit rows of every trained intralink of ``world`` against its stored initial state."""
    from creation.analysis import audit
    rows = []
    folder = intralink_dir(world)
    for name in world.spec.names:
        ipath = os.path.join(folder, f"{name}_init.npz")
        wpath = os.path.join(folder, f"{name}.npz")
        if not (os.path.exists(ipath) and os.path.exists(wpath)):
            continue
        with np.load(ipath) as fi, np.load(wpath) as fw:
            init = {k.replace("__", "."): fi[k] for k in fi.files}
            final = {k.replace("__", "."): fw[k] for k in fw.files}
        rows += audit(init, final, model=f"{world.spec.name}/intralink/{name}")
    return rows
