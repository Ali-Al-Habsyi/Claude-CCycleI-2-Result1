"""Plotting helpers with one consistent visual style for every figure."""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#be185d", "#4d7c0f", "#6b7280",
           "#b45309", "#1e3a8a", "#065f46"]


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 140, "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "legend.fontsize": 8.5, "legend.frameon": False, "figure.constrained_layout.use": True,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
    })


style()


def save(fig, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def heatmap(ax, M: np.ndarray, rows: Sequence[str], cols: Sequence[str], title: str = "", fmt: str = "{:.3f}",
            cmap: str = "viridis_r", vmin=None, vmax=None, annotate: bool = True, colorbar: bool = True,
            log: bool = False, fontsize: float = 7.5):
    data = np.array(M, dtype=float)
    norm = None
    if log:
        finite = data[np.isfinite(data) & (data > 0)]
        norm = matplotlib.colors.LogNorm(vmin=vmin or finite.min(), vmax=vmax or finite.max())
    im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=None if log else vmin, vmax=None if log else vmax,
                   norm=norm, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45 if max(len(str(c)) for c in cols) > 3 else 0, ha="right" if
                       max(len(str(c)) for c in cols) > 3 else "center")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.grid(False)
    ax.set_title(title)
    if annotate:
        lo, hi = np.nanmin(data), np.nanmax(data)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                if np.isfinite(data[i, j]):
                    frac = 0.5 if hi == lo else (data[i, j] - lo) / (hi - lo)
                    color = "white" if (frac > 0.55 if cmap.endswith("_r") else frac < 0.45) else "black"
                    ax.text(j, i, fmt.format(data[i, j]), ha="center", va="center", fontsize=fontsize, color=color)
    if colorbar:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    return im


def curves(ax, xs: Dict[str, Sequence[float]], ys: Dict[str, Sequence[float]], title: str = "", xlabel: str = "",
           ylabel: str = "", logy: bool = False, logx: bool = False, markers: bool = False):
    for i, key in enumerate(ys):
        ax.plot(xs[key] if isinstance(xs, dict) else xs, ys[key], label=key, color=PALETTE[i % len(PALETTE)],
                marker="o" if markers else None, ms=3, lw=1.6)
    if logy:
        ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()


def bars(ax, labels: Sequence[str], values: Sequence[float], errors: Optional[Sequence[Sequence[float]]] = None,
         title: str = "", ylabel: str = "", colors: Optional[Sequence[str]] = None, logy: bool = False,
         annotate: bool = True, fmt: str = "{:.3f}", rotation: int = 30, hline: Optional[float] = None,
         hline_label: str = ""):
    x = np.arange(len(labels))
    colors = colors or [PALETTE[i % len(PALETTE)] for i in range(len(labels))]
    yerr = None
    if errors is not None:
        yerr = np.array([[v - lo for v, (lo, hi) in zip(values, errors)], [hi - v for v, (lo, hi) in zip(values, errors)]])
    ax.bar(x, values, color=colors, yerr=yerr, capsize=3, edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rotation, ha="right" if rotation else "center")
    if logy:
        ax.set_yscale("log")
    if annotate:
        for xi, v in zip(x, values):
            ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=7)
    if hline is not None:
        ax.axhline(hline, color="black", ls="--", lw=1, label=hline_label)
        if hline_label:
            ax.legend()
    ax.set_title(title)
    ax.set_ylabel(ylabel)


def scatter_identity(ax, x, y, labels: Optional[Sequence[str]] = None, title: str = "", xlabel: str = "",
                     ylabel: str = "", log: bool = False, color=None):
    ax.scatter(x, y, s=18, color=color or PALETTE[0], edgecolor="black", linewidth=0.3, zorder=3)
    lo = min(np.min(x), np.min(y))
    hi = max(np.max(x), np.max(y))
    ax.plot([lo, hi], [lo, hi], color="gray", ls="--", lw=1)
    if labels is not None:
        for xi, yi, lab in zip(x, y, labels):
            ax.annotate(lab, (xi, yi), fontsize=6, xytext=(2, 2), textcoords="offset points")
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def draw_graph(ax, nodes: Sequence[str], edges: Sequence[tuple], pos: Dict[str, tuple], edge_values: Optional[Dict] = None,
               node_colors: Optional[Dict[str, str]] = None, title: str = "", cmap: str = "viridis_r",
               curved: bool = True, node_size: float = 420, labels: Optional[Dict[str, str]] = None,
               vmin=None, vmax=None, fontsize: float = 8):
    cm = plt.get_cmap(cmap)
    vals = list(edge_values.values()) if edge_values else [0.0]
    lo = vmin if vmin is not None else min(vals)
    hi = vmax if vmax is not None else max(vals)
    for (u, v) in edges:
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        val = edge_values.get((u, v)) if edge_values else None
        color = cm((val - lo) / (hi - lo + 1e-12)) if val is not None else "#9ca3af"
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, shrinkA=10, shrinkB=10,
                                    connectionstyle="arc3,rad=0.12" if curved else "arc3"))
    for n in nodes:
        x, y = pos[n]
        ax.scatter([x], [y], s=node_size, color=(node_colors or {}).get(n, "#bfdbfe"), edgecolor="black", zorder=5)
        ax.text(x, y, (labels or {}).get(n, n), ha="center", va="center", fontsize=fontsize, zorder=6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)
    if edge_values:
        sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(lo, hi))
        plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)


def circle_layout(nodes: Sequence[str], radius: float = 1.0, start: float = np.pi / 2) -> Dict[str, tuple]:
    n = len(nodes)
    return {v: (radius * np.cos(start - 2 * np.pi * i / n), radius * np.sin(start - 2 * np.pi * i / n))
            for i, v in enumerate(nodes)}


def sample_panel(ax, x: np.ndarray, title: str = "", cmap: str = "magma"):
    if x.ndim == 2:
        ax.imshow(x, cmap=cmap, aspect="auto")
    else:
        ax.plot(x, lw=0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8)
    ax.grid(False)


def violin(ax, data: Sequence[Sequence[float]], labels: Sequence[str], title: str = "", ylabel: str = "",
           logy: bool = False):
    parts = ax.violinplot([np.asarray(d) for d in data], showmedians=True)
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor(PALETTE[i % len(PALETTE)])
        body.set_alpha(0.6)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    if logy:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_ylabel(ylabel)


def scatter(ax, x, y, labels: Optional[Sequence[str]] = None, title: str = "", xlabel: str = "", ylabel: str = "",
            color=None, logx: bool = False, logy: bool = False):
    """Plain scatter plot (no identity line) with optional point labels."""
    ax.scatter(x, y, s=22, color=color or PALETTE[0], edgecolor="black", linewidth=0.3, zorder=3)
    if labels is not None:
        for xi, yi, lab in zip(x, y, labels):
            ax.annotate(lab, (xi, yi), fontsize=6, xytext=(2, 2), textcoords="offset points")
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
