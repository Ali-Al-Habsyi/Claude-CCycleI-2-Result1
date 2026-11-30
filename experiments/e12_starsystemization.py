"""E12 — DLStarSystemization: sampling brains, learning to the 2nd and 3rd order.

Ten intralinks ("brains") of node D4 are trained on the same data with
different optimisers / learning rates / seeds ("ADAM → RMSProp → v = 5 → …").
Order 2: affine interlinks between every pair of brains.  Order 3: the
composition law of those interlinks (holonomy of cycles of maps).  The
function-space similarity (CKA) is contrasted with parameter-space distance.
"""
import numpy as np

from common import fig_path, load_data, default_world, log, save_result

from creation.analysis import audit, spearman, summarize_audit
from creation.optim import TrainConfig
from creation.star import (DEFAULT_VARIATIONS, Intralink, IntralinkConfig, cka_matrix, holonomy, interbrain_maps,
                           parameter_space_distances, train_intralink)
from creation.viz import plots

NODE = "D4"

if __name__ == "__main__":
    world = default_world()
    data = load_data(world)
    node = world.spec.nodes[world.node_index[NODE]]
    xtr, xva, xte = data.flat(NODE, "train"), data.flat(NODE, "val"), data.flat(NODE, "test")
    brains, audits = [], []
    for var in DEFAULT_VARIATIONS:
        link = Intralink(NODE, node.modality, node.shape, IntralinkConfig(latent_dim=16), rng=np.random.default_rng(var["seed"]))
        init = link.state_dict()
        kw = {k: var[k] for k in ("momentum",) if k in var}
        cfg = TrainConfig(steps=2500, lr=var["lr"], optimizer=var["optimizer"], weight_decay=var.get("weight_decay", 0.0),
                          batch_size=128, eval_every=500, seed=var["seed"], optimizer_kwargs=kw)
        hist = train_intralink(link, xtr, xva, cfg)
        rec = link.decode_array(link.encode_array(xte))
        brains.append({"config": var, "link": link, "test_nmse": data.nmse(NODE, rec, "test"), "init": init,
                       "codes_train": link.encode_array(xtr[:8000]), "codes_test": link.encode_array(xte)})
        audits += audit(init, link.state_dict(), model=f"brain:{var['optimizer']}:{var['seed']}")
        log(f"brain {var}: test NMSE {brains[-1]['test_nmse']:.4f}")

    tr = [b["codes_train"] for b in brains]
    te = [b["codes_test"] for b in brains]
    CKA = cka_matrix(te)
    R2, maps = interbrain_maps(tr, te)
    hol = holonomy(te, maps)
    PD = parameter_space_distances([b["link"].state_dict() for b in brains])
    iu = np.triu_indices(len(brains), 1)
    corr = spearman(PD[iu], CKA[iu])
    labels = [f"{b['config']['optimizer']}·{b['config']['seed']}" for b in brains]
    log(f"mean off-diagonal CKA {CKA[iu].mean():.3f}, mean inter-brain R² {R2[~np.eye(len(brains), dtype=bool)].mean():.4f}, "
        f"holonomy {hol}")

    fig, axes = plots.plt.subplots(1, 3, figsize=(17, 4.8))
    plots.heatmap(axes[0], CKA, labels, labels, "Order 1 → function space: linear CKA of brains", fmt="{:.2f}", cmap="viridis",
                  fontsize=6)
    plots.heatmap(axes[1], R2, labels, labels, "Order 2: R² of affine interlink brain_i → brain_j", fmt="{:.3f}",
                  cmap="viridis", fontsize=6)
    plots.scatter(axes[2], PD[iu], CKA[iu], None, f"parameter distance vs CKA (Spearman ρ={corr['rho']:.2f})",
                  "relative parameter-space distance", "CKA (function space)")
    plots.save(fig, fig_path("e12_brains"))
    save_result("e12_starsystemization", {
        "node": NODE, "brains": [{"config": b["config"], "test_nmse": b["test_nmse"]} for b in brains],
        "cka": CKA, "interbrain_r2": R2, "holonomy": hol, "parameter_distance": PD,
        "spearman_param_vs_cka": corr, "audit_summary": summarize_audit(audits), "audit": audits})
    log("done")
