"""E18 — Mathematical and graph-theoretic technicality checks (with errata).

* matrix exponentials, Jordan blocks, the Fibonacci matrix and linear ODEs
  (the proposal's "first technicality check"), verified numerically
* graph theory of DL-StarSystems: vertex–edge swap of CBGs (growth, when the
  dual is again complete), the ▽-algebra, counts of combinatoric integrations
"""
import numpy as np
from scipy.linalg import expm

from common import fig_path, log, save_result

from creation.graph import (complete_bidirectional_graph, count_combinatoric_integrations, line_graph, nabla_properties,
                            regular_line_graph_sequence, verify_line_graph_sequence)
from creation.mathcheck import PHI, fibonacci, run_checks
from creation.viz import plots

if __name__ == "__main__":
    checks = run_checks()
    log(f"math checks all passed: {checks['all_passed']}")
    lg = {}
    for n in range(2, 8):
        g = line_graph(complete_bidirectional_graph(n)) if n <= 7 else None
        seq = regular_line_graph_sequence(n, 5)
        lg[n] = {"sequence": seq, "explicit_L1_vertices": g.n, "explicit_L1_complete": g.is_complete_bidirectional(),
                 "explicit_L1_regular_degree": int(g.degrees()[0]) if g.n else 0,
                 "verified_against_explicit_construction": verify_line_graph_sequence(n, 3 if n <= 5 else 1)}
    counts = [count_combinatoric_integrations(n) for n in range(2, 13)]
    nab = nabla_properties()
    errata_graph = [
        {"location": "CREATION_CONSTRUCTION_CYCLE_2_PRIME, p. 2",
         "claim": "the vertex-edge-swap brings rise to dual CBG's of higher orders only if the original CBG is of order ≥ 3",
         "verified": "L(K_3) = K_3 is the only complete dual (constant size: infinite interlinking without growth); for n ≥ 4 "
                     "L(K_n) is the triangular graph T(n) — (2n−4)-regular on n(n−1)/2 vertices, not complete — and the "
                     "sizes grow super-exponentially; for n = 2 interlinking dies out after one order"},
        {"location": "WORMPROPAGATION_PRIME, p. 7", "claim": "the ▽-algebra … Now consider the Group (G, ▽)",
         "verified": nab["structure"] + " — " + nab["inverse_argument"]},
        {"location": "CROSSDL_DERIVATIVES, p. 2", "claim": "M = (M_AB, …, M_IE): 31 matrices",
         "verified": "the equations use 36 matrices; M_FA, M_FB, M_FC, M_FD, M_FE are missing from the list"},
    ]

    fig, axes = plots.plt.subplots(1, 3, figsize=(16, 4.2))
    t = np.linspace(0, 1.5, 60)
    F_ = np.array([[1.0, 1.0], [1.0, 0.0]])
    traj = np.array([expm(s * F_) @ np.array([1.0, 0.0]) for s in t])
    modal = np.array([(np.exp(PHI * s) * np.array([PHI, 1]) - np.exp(-s / PHI) * np.array([-1 / PHI, 1])) / np.sqrt(5) for s in t])
    axes[0].plot(t, traj[:, 0], label="x₁ = e^{tF}x₀", lw=2)
    axes[0].plot(t, modal[:, 0], "--", label="modal form (corrected)", lw=2)
    axes[0].plot(t, traj[:, 1], label="x₂", lw=2)
    axes[0].set_title("x' = F x, F = [[1,1],[1,0]], x(0) = [1, 0]")
    axes[0].legend()
    n = np.arange(1, 40)
    axes[1].semilogy(n, [fibonacci(k) for k in n], "o", ms=3, label="F(n)")
    axes[1].semilogy(n, PHI ** n / np.sqrt(5), label="φⁿ/√5")
    axes[1].set_title("Fibonacci numbers from matrix powers")
    axes[1].legend()
    rows = [[lg[k]["sequence"][j]["vertices"] if j < len(lg[k]["sequence"]) else 0 for j in range(6)] for k in range(2, 8)]
    plots.heatmap(axes[2], np.log10(np.maximum(np.array(rows, dtype=float), 1)), [f"K{k}" for k in range(2, 8)],
                  [f"L^{j}" for j in range(6)], "log10 |V(L^k(K_n))| (vertex–edge swaps)", fmt="{:.1f}", cmap="viridis")
    plots.save(fig, fig_path("e18_math"))
    save_result("e18_math", {"math_checks": checks, "line_graphs": lg, "combinatoric_counts": counts, "nabla": nab,
                             "errata": checks["errata"] + errata_graph})
    log("done")
