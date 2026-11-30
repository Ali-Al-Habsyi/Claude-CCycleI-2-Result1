"""Symbolic generator of the DLCosmos matrix algebra.

The documents ask to "give all the matrix algebra for all the first-order
interlinks for the proper StarSystem of node-count 3,4,5,6,7, and second-order
interlink of node-count 3" and "all L_CE-derivatives for backpropagative
training over the full Star".  Writing these by hand produced 114 pages for a
single 3-node system (CROSSDL_DERIVATIVES).  This module generates them for
any graph:

* node equations      x_v(M) = σ( ⊕_{u ∈ in(v)} M_{uv} x_u(M) )
* complete parameter list M = (M_{uv})_{(u,v) ∈ E}
* sensitivity (InnerConvergence) recursions
      ∂x_v/∂M_{ab} = σ'(·) ⊙ ( ⊕_{u ∈ in(v)} ( δ_{(u,v),(a,b)} [x_a] + M_{uv} ∂x_u/∂M_{ab} ) )
* all-towards-one elimination (one substitution level) for a target node
* loss derivatives ∂Q^T/∂M_{ab} = 2 Σ_i (x̂^i_T − x^i_T) ⊙ ∂x̂^i_T/∂M_{ab}
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .cbg import Graph, complete_bidirectional_graph, interlink_hierarchy


# --------------------------------------------------------------------------
# cosmos graphs
# --------------------------------------------------------------------------
def doc_exact_cosmos_graph() -> Graph:
    """The DLCosmos of CROSSDL_DERIVATIVES: data nodes A, C, E; first-order
    interlink nodes B (A–C), D (C–E), F (E–A), all six mutually linked (K6);
    terminal (order −1) nodes G, H, I attached to A, C, E."""
    core = ["A", "B", "C", "D", "E", "F"]
    edges = [(u, v) for u in core for v in core if u != v]
    for data_node, terminal in (("A", "G"), ("C", "H"), ("E", "I")):
        edges += [(data_node, terminal), (terminal, data_node)]
    roles = {"A": "data", "C": "data", "E": "data", "B": "interlink", "D": "interlink", "F": "interlink",
             "G": "terminal", "H": "terminal", "I": "terminal"}
    return Graph(core + ["G", "H", "I"], edges, {"kind": "doc_exact", "roles": roles,
                                                 "interlink_parents": {"B": ("A", "C"), "D": ("C", "E"),
                                                                       "F": ("E", "A")}})


def cosmos_graph(n_data: int, interlink_order: int = 1, topology: str = "complete",
                 connectivity: str = "complete", terminals: bool = False,
                 names: Optional[Sequence[str]] = None, max_nodes: Optional[int] = None) -> Graph:
    """General N-node, m-th interlink-order cosmos graph.

    ``connectivity='complete'`` links every pair of nodes in both directions
    (the CBG over data and interlink nodes, as in the 3rd-order DLCOSMOS);
    ``'hierarchical'`` links the data nodes completely and every interlink
    node bidirectionally to its two parents and to its siblings that share a
    parent (sparse line-graph wiring, needed for large n).
    """
    names = list(names) if names is not None else [f"D{i + 1}" for i in range(n_data)]
    levels = interlink_hierarchy(names, interlink_order, topology=topology, max_nodes=max_nodes)
    nodes, roles, parents = [], {}, {}
    for lvl in levels:
        for i, nm in enumerate(lvl.names):
            nodes.append(nm)
            roles[nm] = "data" if lvl.order == 0 else f"interlink{lvl.order}"
            if lvl.order > 0:
                prev = levels[lvl.order - 1].names
                a, b = lvl.parents[i]
                parents[nm] = (prev[a], prev[b])
    edges = []
    if connectivity == "complete":
        edges = [(u, v) for u in nodes for v in nodes if u != v]
    elif connectivity == "hierarchical":
        es = set()
        data = levels[0].names
        es.update((u, v) for u in data for v in data if u != v)
        for child, (a, b) in parents.items():
            for p in (a, b):
                es.add((p, child))
                es.add((child, p))
        by_parent: Dict[str, List[str]] = {}
        for child, (a, b) in parents.items():
            by_parent.setdefault(a, []).append(child)
            by_parent.setdefault(b, []).append(child)
        for siblings in by_parent.values():
            for u in siblings:
                for v in siblings:
                    if u != v:
                        es.add((u, v))
        edges = sorted(es, key=lambda e: (nodes.index(e[0]), nodes.index(e[1])))
    else:
        raise ValueError(connectivity)
    if terminals:
        for d in levels[0].names:
            t = f"T({d})"
            nodes.append(t)
            roles[t] = "terminal"
            edges += [(d, t), (t, d)]
    return Graph(nodes, edges, {"kind": "cosmos", "roles": roles, "interlink_parents": parents,
                                "n_data": n_data, "order": interlink_order, "topology": topology,
                                "connectivity": connectivity})


# --------------------------------------------------------------------------
# symbolic algebra
# --------------------------------------------------------------------------
def _latex_label(name: str) -> str:
    if re.fullmatch(r"[A-Z]", name):
        return name
    label = name.replace("T(", "t(").replace("↔", "").replace("[", "(").replace("]", ")").replace("D", "")
    if label.startswith("(") and label.endswith(")") and label.count("(") == 1:
        label = label[1:-1]
    return label


class SymbolicCosmos:
    def __init__(self, graph: Graph):
        self.graph = graph
        self.params = list(graph.edges)
        self.in_nb = {v: graph.in_neighbors(v) for v in graph.nodes}

    # ---------------------------------------------------------------- names
    def x(self, v: str, latex: bool = True) -> str:
        return f"x_{{{_latex_label(v)}}}" if latex else f"x_{v}"

    def M(self, u: str, v: str, latex: bool = True) -> str:
        return f"M_{{{_latex_label(u)}{_latex_label(v)}}}" if latex else f"M_{u}{v}"

    # ------------------------------------------------------------ equations
    def preactivation(self, v: str, latex: bool = True) -> str:
        sep = r" \oplus " if latex else " ⊕ "
        return sep.join(f"{self.M(u, v, latex)} {self.x(u, latex)}" for u in self.in_nb[v])

    def node_equation(self, v: str, latex: bool = True) -> str:
        sig = r"\sigma" if latex else "σ"
        return f"{self.x(v, latex)} = {sig}\\left({self.preactivation(v, latex)}\\right)" if latex else \
            f"{self.x(v, latex)} = {sig}({self.preactivation(v, latex)})"

    def sensitivity_equation(self, v: str, param: Tuple[str, str], latex: bool = True) -> str:
        a, b = param
        d = (lambda u: rf"\frac{{\partial {self.x(u)}}}{{\partial {self.M(a, b)}}}") if latex else \
            (lambda u: f"∂x_{u}/∂M_{a}{b}")
        terms = []
        for u in self.in_nb[v]:
            t = f"{self.M(u, v, latex)} {d(u)}"
            if (u, v) == (a, b):
                t = (f"\\left([{self.x(a)}] + {t}\\right)" if latex else f"([x_{a}] + {t})")
            terms.append(t)
        sep = r" \oplus " if latex else " ⊕ "
        if latex:
            return (rf"{d(v)} = \sigma'\left({self.preactivation(v)}\right) \cdot \left({sep.join(terms)}\right)")
        return f"{d(v)} = σ'({self.preactivation(v, False)}) · ({sep.join(terms)})"

    def substitution(self, target: str, latex: bool = True) -> str:
        """All-towards-one elimination: substitute every neighbour equation once."""
        sig = r"\sigma" if latex else "σ"
        parts = []
        for u in self.in_nb[target]:
            parts.append(f"{self.M(u, target, latex)} {sig}\\left({self.preactivation(u, latex)}\\right)" if latex
                         else f"{self.M(u, target, latex)} {sig}({self.preactivation(u, latex)})")
        sep = r" \oplus " if latex else " ⊕ "
        return f"\\hat{{{self.x(target)}}} = {sig}\\left({sep.join(parts)}\\right)" if latex else \
            f"x̂_{target} = {sig}({sep.join(parts)})"

    def loss_derivative(self, target: str, param: Tuple[str, str], latex: bool = True) -> str:
        a, b = param
        if latex:
            return (rf"\frac{{\partial Q^{{{_latex_label(target)}}}}}{{\partial {self.M(a, b)}}} = 2\sum_{{i=1}}^{{N}}"
                    rf"\left(\hat{{x}}^i_{{{_latex_label(target)}}} - x^i_{{{_latex_label(target)}}}\right)"
                    rf" \cdot \frac{{\partial \hat{{x}}^i_{{{_latex_label(target)}}}}}{{\partial {self.M(a, b)}}}")
        return f"∂Q^{target}/∂M_{a}{b} = 2 Σ_i (x̂^i_{target} − x^i_{target}) · ∂x̂^i_{target}/∂M_{a}{b}"

    # --------------------------------------------------------------- counts
    def counts(self) -> Dict[str, int]:
        n_sens = len(self.graph.nodes) * len(self.params)
        terms = sum(len(self.in_nb[v]) for v in self.graph.nodes) * len(self.params)
        return {"nodes": len(self.graph.nodes), "matrices": len(self.params), "node_equations": len(self.graph.nodes),
                "sensitivity_equations": n_sens, "sensitivity_terms": terms,
                "loss_derivatives_per_target": len(self.params)}

    # --------------------------------------------------------------- export
    def export_markdown(self, path: str, title: str, max_sensitivity: Optional[int] = None,
                        target: Optional[str] = None) -> Dict[str, int]:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        c = self.counts()
        roles = self.graph.meta.get("roles", {})
        lines = [f"# {title}", "", "Auto-generated by `creation.graph.symbolic` (do not edit by hand).", "",
                 "| quantity | count |", "|---|---|"]
        lines += [f"| {k.replace('_', ' ')} | {v} |" for k, v in c.items()]
        lines += ["", "## Nodes", "", "| node | role | in-degree |", "|---|---|---|"]
        lines += [f"| ${self.x(v)}$ | {roles.get(v, '')} | {len(self.in_nb[v])} |" for v in self.graph.nodes]
        lines += ["", "## Parameter list M (complete)", "", ", ".join(f"${self.M(u, v)}$" for u, v in self.params), "",
                  "## Node equations (OuterConvergence fixed point)", ""]
        lines += [f"$$ {self.node_equation(v)} $$" for v in self.graph.nodes]
        target = target or self.graph.nodes[-1]
        lines += ["", f"## All-towards-one elimination for ${self.x(target)}$", "", f"$$ {self.substitution(target)} $$",
                  "", "## Sensitivity recursions (InnerConvergence)", ""]
        written = 0
        for param in self.params:
            if max_sensitivity is not None and written >= max_sensitivity:
                lines.append(f"\n*… {c['sensitivity_equations'] - written} further sensitivity equations omitted "
                             f"(identical structure).*")
                break
            lines.append(f"### Derivatives with respect to ${self.M(*param)}$")
            for v in self.graph.nodes:
                lines.append(f"$$ {self.sensitivity_equation(v, param)} $$")
                written += 1
        lines += ["", f"## Loss derivatives for target ${self.x(target)}$", ""]
        for param in self.params[: (max_sensitivity or len(self.params))]:
            lines.append(f"$$ {self.loss_derivative(target, param)} $$")
        text = "\n".join(lines) + "\n"
        with open(path, "w") as fh:
            fh.write(text)
        return {**c, "written_sensitivities": written, "characters": len(text)}


def first_order_family(node_counts: Sequence[int] = (3, 4, 5, 6, 7)) -> List[Dict[str, int]]:
    """Counts for the first-order interlink cosmos of every node count."""
    rows = []
    for n in node_counts:
        g = cosmos_graph(n, interlink_order=1, topology="complete", connectivity="complete")
        rows.append({"data_nodes": n, **SymbolicCosmos(g).counts()})
    return rows
