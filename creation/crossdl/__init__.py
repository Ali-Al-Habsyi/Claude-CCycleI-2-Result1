"""Cross-DL: rings, cross-backpropagation, cluster systems, functional regression."""
from .cluster import (
    HierarchicalCluster,
    adjusted_rand_index,
    agglomerate,
    cut,
    dataspace_distance,
    merges_from_linkage,
    ridge_r2_matrix,
)
from .functional_regression import (
    DOC_PARENTS,
    CyclicSEM,
    GatedRegressor,
    fiml_estimate,
    fit_regressors,
    gibbs_dependency_network,
    learn_structure,
    linear_system,
    loop_bootstrap,
    ols_estimate,
    predict_reg,
    rbf_mmd,
    sample_linear,
    structure_metrics,
)
from .linksystem import GraphLinkSystem, nmse
from .ring import CrossDLRing, merged_ring_system, train_all_links
from .triangle import run_triangle

__all__ = [
    "GraphLinkSystem", "nmse", "CrossDLRing", "merged_ring_system", "train_all_links", "run_triangle",
    "HierarchicalCluster", "adjusted_rand_index", "agglomerate", "cut", "dataspace_distance", "merges_from_linkage",
    "ridge_r2_matrix", "DOC_PARENTS", "CyclicSEM", "GatedRegressor", "fiml_estimate", "learn_structure",
    "linear_system", "loop_bootstrap", "fit_regressors", "gibbs_dependency_network", "ols_estimate", "predict_reg", "rbf_mmd", "sample_linear",
    "structure_metrics",
]
