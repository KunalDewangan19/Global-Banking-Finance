"""Publication-grade Matplotlib/Seaborn styling (300 DPI, bold large serif fonts, zero overlap)."""

import os
import matplotlib as mpl
if "ipykernel" not in __import__("sys").modules and not os.environ.get("KEEP_MPL_BACKEND"):
    mpl.use("Agg", force=True)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
from pathlib import Path
from .config import DPI


def apply_pub_style(dpi: int = DPI):
    """Apply consistent Q1 journal publication style globally."""
    sns.set_style(
        "whitegrid",
        {
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "grid.color": "#D5D8DC",
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
        },
    )
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "figure.dpi": 120,
            "savefig.dpi": dpi,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "font.weight": "bold",
            "mathtext.fontset": "stix",
            "axes.titlesize": 15.5,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.labelsize": 13.5,
            "axes.labelweight": "bold",
            "axes.labelpad": 8,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11.5,
            "legend.title_fontsize": 12,
            "legend.framealpha": 0.96,
            "legend.edgecolor": "#555555",
            "figure.titlesize": 16.5,
            "figure.titleweight": "bold",
            "axes.edgecolor": "#222222",
            "axes.linewidth": 1.25,
            "axes.grid": True,
            "grid.alpha": 0.45,
            "grid.linestyle": "--",
            "text.color": "#111111",
            "axes.labelcolor": "#111111",
            "xtick.color": "#111111",
            "ytick.color": "#111111",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.16,
        }
    )


def bold_ticks(ax, x_rot=0, y_rot=0, x_ha="center"):
    """Force bold tick labels on 2D axes."""
    for lbl in ax.get_xticklabels():
        lbl.set_fontweight("bold")
        if x_rot:
            lbl.set_rotation(x_rot)
            lbl.set_horizontalalignment(x_ha)
    for lbl in ax.get_yticklabels():
        lbl.set_fontweight("bold")
        if y_rot:
            lbl.set_rotation(y_rot)


def bold_ticks_3d(ax, x_rot=12, y_rot=-10):
    """Force crisp bold tick labels and generous label pads on 3D axes."""
    ax.tick_params(axis="x", labelsize=10.5, pad=3)
    ax.tick_params(axis="y", labelsize=10.5, pad=3)
    ax.tick_params(axis="z", labelsize=10.5, pad=5)
    for lbl in ax.get_xticklabels():
        lbl.set_fontweight("bold")
        lbl.set_rotation(x_rot)
    for lbl in ax.get_yticklabels():
        lbl.set_fontweight("bold")
        lbl.set_rotation(y_rot)
    for lbl in ax.get_zticklabels():
        lbl.set_fontweight("bold")


def save_pub_fig(fig, path: Path, dpi: int = DPI, close: bool = True, tight_rect=None):
    """Save a publication-ready figure with zero clipping and clean white background."""
    fig.patch.set_facecolor("white")
    for a in fig.axes:
        try:
            a.set_facecolor("white")
        except Exception:
            pass
    if tight_rect is not None:
        try:
            fig.tight_layout(rect=tight_rect, pad=1.6)
        except Exception:
            pass
    else:
        try:
            fig.tight_layout(pad=1.6)
        except Exception:
            pass
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.16)
    if close:
        plt.close(fig)


def lowess_smooth(x, y, frac=0.25, n_grid=120):
    """Tricube-weighted local linear regression smoother."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    n = len(xs)
    r = max(5, int(np.ceil(frac * n)))
    grid = np.linspace(xs.min(), xs.max(), n_grid)
    yest = np.zeros_like(grid)
    for idx, x0 in enumerate(grid):
        dists = np.abs(xs - x0)
        h = np.partition(dists, min(r, n - 1))[min(r, n - 1)]
        if h <= 1e-12:
            h = 1e-6
        u = np.clip(dists / h, 0.0, 1.0)
        w = (1.0 - u ** 3) ** 3
        sw = np.sum(w)
        if sw <= 1e-12:
            yest[idx] = np.mean(ys)
            continue
        x_bar = np.sum(w * xs) / sw
        y_bar = np.sum(w * ys) / sw
        denom = np.sum(w * (xs - x_bar) ** 2)
        b1 = np.sum(w * (xs - x_bar) * (ys - y_bar)) / denom if denom > 1e-12 else 0.0
        yest[idx] = y_bar + b1 * (x0 - x_bar)
    return grid, yest


def draw_treemap(ax, values, labels, colors, title, min_area=0.028):
    """Recursive binary-split treemap with bold high-contrast non-overlapping labels."""
    total = sum(values)
    items = sorted(zip(values, labels, colors), key=lambda t: t[0], reverse=True)

    def layout(rect, sub):
        x, y, w, h = rect
        if len(sub) == 1:
            v, lbl, col = sub[0]
            ax.add_patch(
                mpatches.Rectangle(
                    (x, y), w, h, facecolor=col, edgecolor="white", linewidth=2.2
                )
            )
            pct = 100.0 * v / total
            if w * h >= min_area:
                lum = mpl.colors.rgb_to_hsv(mpl.colors.to_rgb(col))[2]
                txt_col = "white" if lum < 0.78 else "#111111"
                fsize = 11.5 if w * h > 0.12 else 9.5
                ax.text(
                    x + w / 2,
                    y + h / 2,
                    f"{lbl}\n{v:,}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=fsize,
                    fontweight="bold",
                    color=txt_col,
                )
            return
        s_tot = sum(t[0] for t in sub)
        acc = 0
        split = 1
        for i, t in enumerate(sub):
            acc += t[0]
            if acc >= s_tot / 2:
                split = max(1, min(len(sub) - 1, i + 1))
                break
        left, right = sub[:split], sub[split:]
        frac = sum(t[0] for t in left) / s_tot
        if w >= h:
            layout((x, y, w * frac, h), left)
            layout((x + w * frac, y, w * (1 - frac), h), right)
        else:
            layout((x, y, w, h * frac), left)
            layout((x, y + h * frac, w, h * (1 - frac)), right)

    layout((0, 0, 1, 1), items)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title, fontsize=15, fontweight="bold", pad=12)


def draw_waffle(ax, counts_dict, colors, title):
    """10x10 waffle chart with external non-overlapping legend."""
    total = sum(counts_dict.values())
    cells = []
    labels_pct = []
    rem = 100
    items = list(counts_dict.items())
    for i, (k, v) in enumerate(items):
        n_c = round(100 * v / total) if i < len(items) - 1 else rem
        n_c = max(0, min(rem, n_c))
        rem -= n_c
        cells.extend([i] * n_c)
        labels_pct.append(f"{k}: {v:,} ({100 * v / total:.1f}%)")
    while len(cells) < 100:
        cells.append(len(items) - 1)
    grid = np.array(cells[:100]).reshape(10, 10)
    for r in range(10):
        for c in range(10):
            ax.add_patch(
                mpatches.Rectangle(
                    (c, 9 - r),
                    0.88,
                    0.88,
                    facecolor=colors[grid[r, c] % len(colors)],
                    edgecolor="white",
                    linewidth=1.4,
                )
            )
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(-0.2, 10.2)
    ax.set_aspect("equal")
    ax.axis("off")
    handles = [
        mpatches.Patch(color=colors[i % len(colors)], label=labels_pct[i])
        for i in range(len(items))
    ]
    ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.03, 0.5),
        frameon=True,
        facecolor="white",
        edgecolor="#444444",
        title="Category Share",
        fontsize=11.5,
        title_fontsize=12.5,
    )
    ax.set_title(title, fontsize=15, fontweight="bold", pad=12)
