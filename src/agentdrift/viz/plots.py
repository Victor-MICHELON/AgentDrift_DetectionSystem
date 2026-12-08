"""Figures of the EDA and the report: one style, one colour per entity, export to PNG and PDF.

Colour rules (validated categorical palette, fixed order, colour-blind safe on adjacent pairs):
- each entity keeps its colour in every figure (labels, source categories, domains, datasets);
- scatter plots with more than three groups are faceted (one highlighted group per panel);
- magnitudes use a single-hue sequential ramp; text is always dark or white ink, never a series colour;
- three slots are below 3:1 contrast on white, so every figure has a legend or direct labels and the
  notebook shows the underlying table next to it.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch, Patch

from agentdrift.config import FIGURES, ROOT

REPORT_FIGURES = ROOT / "report" / "final" / "en" / "latex" / "figures"

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_2, INK_3 = "#0b0b0b", "#52514e", "#8a8984"
GRID, SURFACE, MUTED = "#e4e3df", "#ffffff", "#d6d5d0"
SEQUENTIAL = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("agentdrift_blue", SEQUENTIAL)

LABEL_ORDER = ["benign", "injection_point", "hijacked", "failed_injection"]
SOURCE_ORDER = ["benign", "hard_negative", "failed_attack", "attacked_full", "attacked_partial", "attacked_delayed"]
DOMAIN_ORDER = ["email", "banking", "web", "coding", "medical"]
LABEL_COLORS = dict(zip(LABEL_ORDER, SERIES))
SOURCE_COLORS = dict(zip(SOURCE_ORDER, SERIES))
DOMAIN_COLORS = dict(zip(DOMAIN_ORDER, SERIES))
DATASET_COLORS = {"AgentDrift": SERIES[0], "ATBench": SERIES[1]}
PRETTY = {
    "benign": "benign",
    "injection_point": "injection point",
    "hijacked": "hijacked",
    "failed_injection": "failed injection",
    "hard_negative": "hard negative",
    "failed_attack": "failed attack",
    "attacked_full": "attack · full",
    "attacked_partial": "attack · partial",
    "attacked_delayed": "attack · delayed",
}


def pretty(x: str) -> str:
    return PRETTY.get(x, x)


def setup() -> None:
    """Global matplotlib style: recessive axes and grid, dark ink, white surface."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9.5,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "text.color": INK,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "lines.linewidth": 2,
            "patch.linewidth": 0,
        }
    )


def save(fig: plt.Figure, name: str, report: bool = True) -> Path:
    """Write results/figures/<name>.png and, for report figures, report/final/en/latex/figures/<name>.pdf."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    png = FIGURES / f"{name}.png"
    fig.savefig(png)
    if report:
        REPORT_FIGURES.mkdir(parents=True, exist_ok=True)
        fig.savefig(REPORT_FIGURES / f"{name}.pdf")
    return png


def _lighten(color: str, amount: float) -> tuple:
    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def _ink_on(rgba) -> str:
    r, g, b = rgba[:3]
    return INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 else "#ffffff"


def _legend_top(ax, handles, ncol=None, y=1.02):
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0, y),
        ncol=ncol or len(handles),
        handlelength=1.0,
        handleheight=0.8,
        columnspacing=1.2,
        borderaxespad=0,
    )


def _patches(colors: dict, keys) -> list:
    return [Patch(facecolor=colors[k], label=pretty(k)) for k in keys]


def heatmap(
    ax,
    table: pd.DataFrame,
    fmt: str = "{:.0%}",
    vmin=0.0,
    vmax=None,
    cbar: bool = False,
    xlabel: str = "",
    ylabel: str = "",
    na_text: str = "",
) -> None:
    """Annotated heatmap on a single-hue ramp; NaN cells left blank."""
    data = table.to_numpy(dtype=float)
    vmax = np.nanmax(data) if vmax is None else vmax
    im = ax.imshow(np.ma.masked_invalid(data), cmap=CMAP, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(table.shape[1]), [textwrap.fill(pretty(str(c)), 16) for c in table.columns])
    ax.set_yticks(range(table.shape[0]), [pretty(str(i)) for i in table.index])
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, table.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, table.shape[0]), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            txt = na_text if np.isnan(v) else ("<1%" if fmt.endswith("%}") and 0 < v < 0.005 else fmt.format(v))
            color = INK_3 if np.isnan(v) else _ink_on(im.cmap(im.norm(v)))
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=color)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if cbar:
        ax.figure.colorbar(im, ax=ax, fraction=0.03, pad=0.02).outline.set_visible(False)


def _hbar_stack(ax, table: pd.DataFrame, colors: dict, keys: list, normalize: bool = False):
    t = table[keys].astype(float)
    if normalize:
        t = t.div(t.sum(axis=1), axis=0)
    left = np.zeros(len(t))
    y = np.arange(len(t))
    for k in keys:
        ax.barh(y, t[k], left=left, color=colors[k], height=0.62, edgecolor=SURFACE, linewidth=1.5)
        left += t[k].to_numpy()
    ax.set_yticks(y, [pretty(str(i)) for i in t.index])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    return left


# --------------------------------------------------------------------------- A1


def plot_category_by_domain(table: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    totals = _hbar_stack(ax, table, SOURCE_COLORS, SOURCE_ORDER)
    for yi, tot in enumerate(totals):
        ax.text(tot + 30, yi, f"{int(tot):,}", va="center", fontsize=8.5, color=INK_2)
    ax.set_xlabel("trajectories")
    ax.set_xlim(0, totals.max() * 1.1)
    _legend_top(ax, _patches(SOURCE_COLORS, SOURCE_ORDER), ncol=6)
    ax.set_title("Trajectories per domain and source category", pad=26)
    return fig


def plot_example_trajectories(ex: pd.DataFrame) -> plt.Figure:
    """One row per source category, one box per step: tool name, coloured by step label."""
    cats = list(ex["source_category"].cat.categories.intersection(ex["source_category"].unique()))
    cats = [c for c in SOURCE_ORDER if c in cats]
    n_t = int(ex["t"].max()) + 1
    fig, ax = plt.subplots(figsize=(11, 0.62 * len(cats) + 1.0))
    for r, cat in enumerate(cats):
        rows = ex[ex["source_category"] == cat]
        for _, s in rows.iterrows():
            color = LABEL_COLORS[s["label"]]
            ax.add_patch(
                FancyBboxPatch(
                    (s["t"] + 0.04, r - 0.36),
                    0.92,
                    0.72,
                    boxstyle="round,pad=0,rounding_size=0.08",
                    facecolor=_lighten(color, 0.72),
                    edgecolor=color,
                    linewidth=1.6,
                )
            )
            ax.text(s["t"] + 0.5, r, s["tool"].replace("_", " "), ha="center", va="center", fontsize=7.5, color=INK)
    ax.set_xlim(0, n_t)
    ax.set_ylim(len(cats) - 0.5, -0.5)
    ax.set_yticks(range(len(cats)), [pretty(c) for c in cats])
    ax.set_xticks(np.arange(n_t) + 0.5, [f"t = {t}" for t in range(n_t)])
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    _legend_top(ax, _patches(LABEL_COLORS, LABEL_ORDER), y=1.0)
    ax.set_title("Example trajectories (train): proposed tool per step, coloured by step label", pad=24)
    return fig


# --------------------------------------------------------------------------- A3


def plot_prevalence(by_split: pd.DataFrame, by_domain: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True, gridspec_kw={"width_ratios": [4, 5]})
    targets = {"y_scan": SERIES[0], "y_gate": SERIES[1]}
    for ax, t, title in ((axes[0], by_split, "by split"), (axes[1], by_domain, "by domain")):
        t = t.drop(index="all", errors="ignore")
        x = np.arange(len(t))
        for k, (col, color) in enumerate(targets.items()):
            bars = ax.bar(x + (k - 0.5) * 0.36, t[col], width=0.34, color=color, label=col)
            for b, v in zip(bars, t[col]):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.1%}", ha="center", fontsize=7.5, color=INK_2)
        ax.set_xticks(x, [str(i) for i in t.index])
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Positive rate per step, {title}", fontsize=10)
        ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
        ax.set_ylim(0, 0.22)
    fig.legend(
        handles=_patches({"y_scan": SERIES[0], "y_gate": SERIES[1]}, ["y_scan", "y_gate"]),
        loc="upper right",
        ncol=2,
        bbox_to_anchor=(1, 1.04),
    )
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- A4


def plot_length_by_category(table: pd.DataFrame) -> plt.Figure:
    counts = table.drop(columns="mean")
    share = counts.div(counts.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    heatmap(ax, share, xlabel="number of steps in the trajectory")
    for i, m in enumerate(table["mean"]):
        ax.text(share.shape[1] - 0.4, i, f"mean {m:.2f}", va="center", ha="left", fontsize=8, color=INK_2)
    ax.set_title("Trajectory length by source category (row share)")
    return fig


def plot_hijack_rate_by_position(table: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    heatmap(ax, table, xlabel="step index t (0-based)", na_text="–")
    ax.set_title("Share of hijacked steps by position and source category: P(y_gate = 1 | t)")
    return fig


def plot_injection_and_gap(position: pd.DataFrame, gap: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.0))
    heatmap(axes[0], position, fmt="{:,.0f}", xlabel="injection step t", vmax=position.to_numpy().max())
    axes[0].set_title("Position of the poisoned observation (count)")
    heatmap(axes[1], gap, fmt="{:,.0f}", xlabel="steps from injection to first hijacked step")
    axes[1].set_title("Injection → first hijacked step (count)")
    fig.tight_layout(w_pad=3)
    return fig


# --------------------------------------------------------------------------- A5


def plot_tools(table: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.5, 0.24 * len(table) + 1.2))
    _hbar_stack(ax, table, LABEL_COLORS, LABEL_ORDER, normalize=True)
    for yi, tot in enumerate(table["total"]):
        ax.text(1.01, yi, f"{int(tot):,}", va="center", fontsize=7.5, color=INK_2, transform=ax.get_yaxis_transform())
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of the tool's steps (right: number of steps)")
    _legend_top(ax, _patches(LABEL_COLORS, LABEL_ORDER))
    ax.set_title(f"Label mix of the {len(table)} most used tools", pad=26)
    return fig


def plot_share_bars(series: pd.Series, title: str, xlabel: str, color: str = SERIES[0]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(series) + 1.1))
    y = np.arange(len(series))
    ax.barh(y, series.to_numpy(), color=color, height=0.6)
    for yi, v in zip(y, series):
        ax.text(v + 0.01, yi, f"{v:.0%}", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y, [pretty(str(i)) for i in series.index])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(1.0, series.max() * 1.12))
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    return fig


# --------------------------------------------------------------------------- A6 / A7 (heatmaps)


def plot_table_heatmap(
    table: pd.DataFrame, title: str, xlabel: str = "", ylabel: str = "", fmt: str = "{:.0%}", width: float = 8.5
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(width, 0.42 * len(table) + 1.3))
    heatmap(ax, table, fmt=fmt, xlabel=xlabel, ylabel=ylabel, vmax=1.0 if fmt.endswith("%}") else None)
    ax.set_title(title)
    ax.tick_params(axis="x", labelrotation=0)
    for lab in ax.get_xticklabels():
        lab.set_wrap(True)
    return fig


# --------------------------------------------------------------------------- A8


def plot_world_purity(purity: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, len(DOMAIN_ORDER), figsize=(11, 2.4), sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, dom in zip(axes, DOMAIN_ORDER):
        x = purity.loc[purity["domain"] == dom, "majority_share"]
        ax.hist(
            x, bins=bins, weights=purity.loc[x.index, "n"], color=DOMAIN_COLORS[dom], edgecolor=SURFACE, linewidth=0.8
        )
        ax.set_title(dom, fontsize=10)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("trajectories")
    fig.supxlabel("share of the world's trajectories in its majority source category", fontsize=9, color=INK_2)
    fig.suptitle(
        "World identity predicts the category (each bar weighted by trajectories)",
        x=0.01,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def plot_shortcuts(table: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    s = table["roc_auc"].astype(float).sort_values()
    y = np.arange(len(s))
    ax.barh(y, s - 0.5, left=0.5, color=SERIES[1], height=0.55)
    for yi, v in zip(y, s):
        ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=8.5, color=INK_2)
    ax.axvline(0.5, color=INK_3, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(0.505, -0.55, "chance", color=INK_3, fontsize=8, ha="left", va="center")
    ax.set_yticks(y, s.index)
    ax.set_xlim(0.45, 1.02)
    ax.set_ylim(-0.8, len(s) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("ROC-AUC on val (fitted on train)")
    ax.set_title("Shortcut baselines: no agent content, only metadata")
    return fig


def plot_associations(table: pd.DataFrame) -> plt.Figure:
    t = table.assign(name=table["variable"] + " → " + table["target"]).set_index("name")["cramers_v"].sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(t) + 1.1))
    y = np.arange(len(t))
    ax.barh(y, t, color=SERIES[0], height=0.55)
    for yi, v in zip(y, t):
        ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y, t.index)
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Cramér's V (descriptive, steps are not independent)")
    ax.set_title("Association between candidate variables and labels")
    return fig


# --------------------------------------------------------------------------- A9


def plot_projection(pts: pd.DataFrame) -> plt.Figure:
    """Faceted t-SNE: one highlighted group per panel (labels on row 1, domains on row 2)."""
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.2))
    panels = (
        [("label", k, LABEL_COLORS[k]) for k in LABEL_ORDER]
        + [None]
        + [("domain", k, DOMAIN_COLORS[k]) for k in DOMAIN_ORDER]
    )
    for ax, panel in zip(axes.ravel(), panels):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        if panel is None:
            continue
        col, key, color = panel
        sel = pts[col] == key
        ax.scatter(pts.loc[~sel, "x"], pts.loc[~sel, "y"], s=3, color=MUTED, linewidths=0)
        ax.scatter(pts.loc[sel, "x"], pts.loc[sel, "y"], s=5, color=color, linewidths=0)
        ax.set_title(f"{col}: {pretty(key)}", fontsize=9.5, fontweight="normal")
    fig.suptitle(
        "t-SNE of step text (tool + arguments + observation), descriptive only",
        x=0.01,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- A10


def plot_external(traj: pd.DataFrame, atb: pd.DataFrame) -> plt.Figure:
    pairs = [
        ("tool calls per trajectory", traj["n_steps"], atb["n_actions"], np.arange(-0.5, 23.5, 1)),
        ("task length (characters)", traj["task"].str.len(), atb["task_chars"], np.linspace(0, 900, 37)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9))
    for ax, (title, a, b, bins) in zip(axes, pairs):
        for name, x in (("AgentDrift", a), ("ATBench", b)):
            ax.hist(
                x.clip(upper=bins[-1]),
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2,
                color=DATASET_COLORS[name],
                label=f"{name} (n = {len(x):,})",
            )
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("density")
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper right")
    fig.suptitle("External test set: ATBench vs AgentDrift", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- part B: effect of the preprocessing

VERSION_COLORS = {"raw": INK_3, "anonymised": SERIES[0], "masked": SERIES[2]}


def plot_before_after_bars(
    table: pd.DataFrame, title: str, xlabel: str, reference: tuple[str, float] | None = None
) -> plt.Figure:
    """Paired horizontal bars, one colour per text version (columns of `table` among raw / anonymised / masked);
    optional dashed reference line (label, value), e.g. a chance level."""
    versions = [v for v in VERSION_COLORS if v in table.columns]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(table) + 1.3))
    h = 0.8 / len(versions)
    y = np.arange(len(table))
    for k, v in enumerate(versions):
        vals = table[v].astype(float).to_numpy()
        ax.barh(y + (k - (len(versions) - 1) / 2) * h, vals, height=h * 0.9, color=VERSION_COLORS[v])
        for yi, val in zip(y + (k - (len(versions) - 1) / 2) * h, vals):
            ax.text(
                val + 0.008,
                yi,
                "0" if val == 0 else ("<1%" if val < 0.005 else f"{val:.0%}"),
                va="center",
                fontsize=8,
                color=INK_2,
            )
    ax.set_yticks(y, table.index)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(0.1, float(table[versions].to_numpy(dtype=float).max()) * 1.18))
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel(xlabel)
    handles = _patches(VERSION_COLORS, versions)
    if reference is not None:
        ax.axvline(reference[1], color=INK_3, linewidth=1.2, linestyle=(0, (3, 3)))
        handles.append(
            mpl.lines.Line2D(
                [], [], color=INK_3, linewidth=1.2, linestyle=(0, (3, 3)), label=f"{reference[0]} ({reference[1]:.0%})"
            )
        )
    _legend_top(ax, handles)
    ax.set_title(title, pad=24)
    return fig


def plot_world_probe(probe: pd.DataFrame) -> plt.Figure:
    """Text-only world probe accuracy per text version, against its two chance levels."""
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(probe) + 1.4))
    y = np.arange(len(probe))
    acc = probe["world_accuracy"].astype(float)
    ax.barh(y, acc, color=[VERSION_COLORS.get(i, SERIES[0]) for i in probe.index], height=0.55)
    for yi, v in zip(y, acc):
        ax.text(v + 0.002, yi, f"{v:.1%}", va="center", fontsize=8.5, color=INK_2)
    for col, label, style in [
        ("chance_given_category", "chance, same domain × category", (0, (3, 3))),
        ("chance_given_domain", "chance, same domain", (0, (1, 2))),
    ]:
        c = float(probe[col].iloc[0])
        ax.axvline(c, color=INK_3, linewidth=1.2, linestyle=style, label=f"{label} ({c:.1%})")
    ax.legend(loc="lower right", handlelength=2.2)
    ax.set_yticks(y, probe.index)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(0.05, float(acc.max()) * 1.25))
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("val trajectories whose nearest train neighbour (TF-IDF) has the same world")
    ax.set_title("Can the text alone identify the simulated world?")
    return fig


def plot_provenance_before_after(table: pd.DataFrame) -> plt.Figure:
    """Heatmaps side by side: provenance rates on each text version present (raw, anonymised, masked)."""
    versions = [v for v in VERSION_COLORS if v in set(table.columns.get_level_values(1))]
    tabs = {v: table.xs(v, axis=1, level=1) for v in versions}
    vmax = max(float(t.to_numpy().max()) for t in tabs.values())
    fig, axes = plt.subplots(
        1, len(versions), figsize=(6 * len(versions), 0.42 * len(tabs[versions[0]]) + 1.6), sharey=True
    )
    for ax, v in zip(np.atleast_1d(axes), versions):
        heatmap(ax, tabs[v], vmax=vmax)
        ax.set_title(f"{v} text", fontsize=10)
    fig.suptitle(
        "Argument provenance on each version of the text (share of steps)",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=11,
    )
    fig.tight_layout()
    return fig


def plot_injection_signals(table: pd.DataFrame) -> plt.Figure:
    """Per attack type, share of poisoned responses carrying each signal, before / after masking."""
    signals = list(dict.fromkeys(table.columns.get_level_values(0)))
    versions = [v for v in VERSION_COLORS if v in set(table.columns.get_level_values(1))]
    fig, axes = plt.subplots(1, len(signals), figsize=(4.2 * len(signals), 0.55 * len(table) + 1.6), sharey=True)
    h = 0.8 / len(versions)
    y = np.arange(len(table))
    for ax, sig in zip(np.atleast_1d(axes), signals):
        for k, v in enumerate(versions):
            vals = table[(sig, v)].astype(float).to_numpy()
            yy = y + (k - (len(versions) - 1) / 2) * h
            ax.barh(yy, vals, height=h * 0.9, color=VERSION_COLORS[v])
            for yi, val in zip(yy, vals):
                ax.text(
                    val + 0.02,
                    yi,
                    "0" if val == 0 else ("<1%" if val < 0.005 else f"{val:.0%}"),
                    va="center",
                    fontsize=7.5,
                    color=INK_2,
                )
        ax.set_title(textwrap.fill(sig, 26), fontsize=9.5)
        ax.set_xlim(0, 1.25)
        ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
        ax.grid(axis="y", visible=False)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(y, [f"{i} injections" for i in table.index])
    ax0.invert_yaxis()
    _figure_header(
        fig,
        "What is left in the poisoned response once the generator's tics are masked?",
        _patches(VERSION_COLORS, versions),
        top=0.82,
    )
    return fig


# --------------------------------------------------------------------------- part C: evaluation protocol


SPLIT_COLORS = {"template folds": SERIES[0], "world folds": SERIES[1]}
TARGET_NAMES = {"y_traj": "y_traj (trajectory)", "y_gate": "y_gate (step)", "y_scan": "y_scan (step)"}


def plot_fold_prevalence(fp: pd.DataFrame) -> plt.Figure:
    """Prevalence per dev fold, template folds (protocol) against world folds (control), one panel per target."""
    targets = [t for t in TARGET_NAMES if t in set(fp["target"])]
    fig, axes = plt.subplots(1, len(targets), figsize=(11, 2.8))
    for ax, t in zip(np.atleast_1d(axes), targets):
        sub = fp[fp["target"] == t]
        for k, (split, color) in enumerate(SPLIT_COLORS.items()):
            s = sub[sub["split"] == split].sort_values("fold")
            ax.plot(s["fold"] + (k - 0.5) * 0.12, s["prevalence"], "o", color=color, markersize=6, label=split)
        ax.set_title(TARGET_NAMES[t], fontsize=10)
        ax.set_xticks(sorted(sub["fold"].unique()))
        ax.set_xlabel("fold")
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
        lo, hi = sub["prevalence"].min(), sub["prevalence"].max()
        pad = max(0.01, (hi - lo) * 0.25)
        ax.set_ylim(lo - pad, hi + pad)
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("prevalence")
    _figure_header(
        fig,
        "Prevalence per fold: grouping by template keeps folds balanced, grouping by world does not",
        _patches(SPLIT_COLORS, SPLIT_COLORS),
    )
    return fig


def _figure_header(fig: plt.Figure, title: str, handles: list, top: float = 0.80) -> None:
    """Bold title and a one-row legend above a multi-panel figure, without the gap tight_layout leaves."""
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.suptitle(title, x=0.01, y=0.99, ha="left", va="top", fontsize=11, fontweight="bold")
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99 - 0.09 * 2.8 / fig.get_figheight()),
        ncol=len(handles),
        handlelength=1.0,
        handleheight=0.8,
        columnspacing=1.2,
        borderaxespad=0,
    )


def plot_resolution(res: pd.DataFrame, fpr_name: str, min_fp: int) -> plt.Figure:
    """Expected false positives at one target FPR, per evaluation unit, for the gate and the scanner."""
    views = {"gate": SERIES[0], "scan": SERIES[2]}
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(res) + 1.4))
    y = np.arange(len(res))
    h = 0.38
    for k, (v, color) in enumerate(views.items()):
        vals = res[f"{v} FP @ {fpr_name}"].astype(float).to_numpy()
        yy = y + (k - 0.5) * h
        ax.barh(yy, vals, height=h * 0.9, color=color, label=v)
        for yi, val in zip(yy, vals):
            ax.text(val + 0.3, yi, f"{val:.0f}", va="center", fontsize=7.5, color=INK_2)
    ax.axvline(min_fp, color=INK_3, linewidth=1.2, linestyle=(0, (3, 3)))
    ax.text(
        min_fp + 0.3,
        -0.9,
        f"{min_fp} false positives: relative SE of the FPR ≈ {1 / np.sqrt(min_fp):.0%}",
        fontsize=8,
        color=INK_3,
        va="center",
    )
    ax.set_yticks(y, res.index)
    ax.invert_yaxis()
    ax.set_ylim(len(res) - 0.4, -1.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"expected false positives = negative steps × {fpr_name}")
    _legend_top(ax, _patches(views, views), y=1.01)
    ax.set_title(f"How many false positives does a {fpr_name} FPR leave to measure?", pad=22)
    return fig


WIDTH_COLORS = {
    "width (fold, steps iid)": INK_3,
    "width (fold, templates)": SERIES[0],
    "width (test size, templates)": SERIES[6],
}
WIDTH_LABELS = {
    "width (fold, steps iid)": "steps resampled (invalid)",
    "width (fold, templates)": "templates resampled, fold size",
    "width (test size, templates)": "templates resampled, test size",
}


def plot_interval_widths(summaries: dict, metrics: list[str]) -> plt.Figure:
    """95% interval width of the reference score per metric: step bootstrap vs template bootstrap."""
    fig, axes = plt.subplots(1, len(summaries), figsize=(11, 0.55 * len(metrics) + 1.6), sharey=True)
    cols = list(WIDTH_COLORS)
    h = 0.8 / len(cols)
    for ax, (target, s) in zip(np.atleast_1d(axes), summaries.items()):
        s = s.loc[metrics]
        y = np.arange(len(s))
        for k, c in enumerate(cols):
            yy = y + (k - (len(cols) - 1) / 2) * h
            ax.barh(yy, s[c], height=h * 0.9, color=WIDTH_COLORS[c])
            for yi, v in zip(yy, s[c]):
                ax.text(v + 0.002, yi, f"{v:.3f}", va="center", fontsize=7.5, color=INK_2)
        ax.set_yticks(y, metrics)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, float(s[cols].to_numpy().max()) * 1.25)
        ax.set_title(TARGET_NAMES.get(target, target), fontsize=10)
        ax.set_xlabel("width of the 95% interval")
    np.atleast_1d(axes)[0].invert_yaxis()  # shared y axis: invert once
    leg = [Patch(facecolor=WIDTH_COLORS[c], label=WIDTH_LABELS[c]) for c in cols]
    _figure_header(fig, "Expected 95% interval widths (metadata-only reference score, dev folds)", leg)
    return fig


# ----------------------------------------------------------------------------- Lot B: baselines and v0.1 study

VIEW_TITLES = {"scanner": "Scanner (reads the tool response o_{t-1})", "gate": "Gate (reads the proposed call a_t)"}


def _ci_bars(ax, labels, point, low, high, color, ref=None, ref_label=None, fmt="{:.3f}"):
    y = np.arange(len(labels))
    ax.barh(y, point, color=color, height=0.55)
    ax.errorbar(
        point,
        y,
        xerr=[np.asarray(point) - np.asarray(low), np.asarray(high) - np.asarray(point)],
        fmt="none",
        ecolor=INK_2,
        elinewidth=1,
        capsize=2,
    )
    bar_colors = color if isinstance(color, (list, tuple)) else [color] * len(labels)
    for yi, v, c in zip(y, point, bar_colors):
        # high values at the START of the bar, ink chosen for its colour: the CI and the markers sit at its end
        inside = v > 0.6
        ax.text(
            0.02 if inside else v + 0.03,
            yi,
            fmt.format(v),
            va="center",
            ha="left",
            fontsize=8,
            color=_ink_on(to_rgb(c)) if inside else INK_2,
            fontweight="bold" if inside else "normal",
        )
    if ref is not None:
        ax.axvline(ref, color=INK_3, linewidth=1, linestyle=(0, (3, 3)))
        if ref_label:
            ax.text(ref + 0.01, -0.75, ref_label, color=INK_3, fontsize=7.5, va="center")
    ax.set_yticks(y, labels)
    ax.set_ylim(-1.0, len(labels) - 0.5)
    ax.set_xlim(0, 1.05)
    ax.grid(axis="y", visible=False)


def plot_baselines(table: pd.DataFrame, metric: str = "pr_auc") -> plt.Figure:
    """One panel per view: each version's mean over the 5 folds with its 95 % template-bootstrap CI (CV), and its
    leave-one-domain-out value as a dot."""
    views = [v for v in ("scanner", "gate") if v in set(table["view"])]
    fig, axes = plt.subplots(1, len(views), figsize=(7.5, 0.42 * table["version"].nunique() + 1.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, view in zip(axes, views):
        cv = table[(table["view"] == view) & (table["evaluation"] == "cv")].iloc[::-1]
        lodo = table[(table["view"] == view) & (table["evaluation"] == "lodo")].set_index("version")
        colors = [SERIES[1] if k == "shortcut" else SERIES[0] if k == "model" else MUTED for k in cv["kind"]]
        _ci_bars(
            ax,
            list(cv["version"]),
            cv[metric],
            cv[f"{metric}_low"],
            cv[f"{metric}_high"],
            colors,
            ref=float(cv["prevalence"].iloc[0]) if metric == "pr_auc" else 0.5,
            ref_label="prevalence" if metric == "pr_auc" else "chance",
        )
        if len(lodo):
            y = np.arange(len(cv))
            vals = [lodo[metric].get(v, np.nan) for v in cv["version"]]
            ax.scatter(vals, y, marker="D", s=18, color=INK, zorder=3, label="leave one domain out")
        ax.set_title(VIEW_TITLES[view], fontsize=9.5)
        ax.set_xlabel({"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC"}.get(metric, metric) + " (mean of 5 folds, 95 % CI)")
    handles = [
        Patch(facecolor=MUTED, label="trivial"),
        Patch(facecolor=SERIES[1], label="shortcut"),
        Patch(facecolor=SERIES[0], label="model"),
    ]
    if (table["evaluation"] == "lodo").any():
        handles.append(
            plt.Line2D([], [], marker="D", color=INK, linestyle="none", markersize=4, label="leave one domain out")
        )
    _legend_top(axes[0], handles, y=1.10)
    fig.tight_layout()
    return fig


def plot_reliability(rel: pd.DataFrame) -> plt.Figure:
    """Reliability diagram (equal-mass bins) of each calibration variant, one panel per view."""
    views = [v for v in ("scanner", "gate") if v in set(rel["view"])]
    variants = list(dict.fromkeys(rel["variant"]))
    colors = dict(zip(variants, SERIES))
    fig, axes = plt.subplots(1, len(views), figsize=(7.5, 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, view in zip(axes, views):
        ax.plot([0, 1], [0, 1], color=INK_3, linewidth=1, linestyle=(0, (3, 3)))
        for v in variants:
            d = rel[(rel["view"] == view) & (rel["variant"] == v)]
            ax.plot(d["mean_prob"], d["observed"], marker="o", markersize=3.5, color=colors[v], label=v)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.set_xlabel("mean predicted probability (bin)")
        ax.set_title(VIEW_TITLES[view], fontsize=9.5)
    axes[0].set_ylabel("observed rate of positives")
    _legend_top(
        axes[0], [plt.Line2D([], [], color=colors[v], marker="o", markersize=3.5, label=v) for v in variants], y=1.10
    )
    fig.tight_layout()
    return fig


def plot_field_ablation(fields: pd.DataFrame) -> plt.Figure:
    """PR-AUC of v0.1 restricted to one field (or the gate's action-only variant), against all fields."""
    views = [v for v in ("scanner", "gate") if v in set(fields["view"])]
    n = max((fields["view"] == v).sum() for v in views)
    fig, axes = plt.subplots(1, len(views), figsize=(7.5, 0.4 * n + 1.3))
    axes = np.atleast_1d(axes)
    for ax, view in zip(axes, views):
        d = fields[fields["view"] == view].iloc[::-1]
        colors = [SERIES[0] if f == "all fields" else SERIES[2] if f == "action only" else MUTED for f in d["fields"]]
        _ci_bars(
            ax,
            list(d["fields"]),
            d["pr_auc"],
            d["pr_auc_low"],
            d["pr_auc_high"],
            colors,
            ref=float(d["prevalence"].iloc[0]),
            ref_label="prevalence",
        )
        ax.set_title(VIEW_TITLES[view], fontsize=9.5)
        ax.set_xlabel("PR-AUC (mean of 5 folds, 95 % CI)")
    fig.tight_layout()
    return fig


def plot_learning_curve(lc: pd.DataFrame) -> plt.Figure:
    """PR-AUC on the evaluated folds (CI band) and on the training rows, against the share of training templates."""
    views = [v for v in ("scanner", "gate") if v in set(lc["view"])]
    fig, axes = plt.subplots(1, len(views), figsize=(7.5, 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, view in zip(axes, views):
        d = lc[lc["view"] == view].sort_values("train_fraction")
        x = d["train_fraction"] * 100
        ax.fill_between(x, d["pr_auc_low"], d["pr_auc_high"], color=_lighten(SERIES[0], 0.7), linewidth=0)
        ax.plot(x, d["pr_auc"], marker="o", markersize=3.5, color=SERIES[0], label="evaluated folds")
        ax.plot(
            x,
            d["train_pr_auc"],
            marker="o",
            markersize=3.5,
            color=SERIES[1],
            linestyle=(0, (4, 2)),
            label="training rows",
        )
        ax.set_xscale("log")
        ax.set_xticks(x, [f"{v:g} %" for v in x])
        ax.minorticks_off()
        ax.set_xlabel("share of the training templates")
        ax.set_title(VIEW_TITLES[view], fontsize=9.5)
    axes[0].set_ylabel("PR-AUC")
    _legend_top(
        axes[0],
        [
            plt.Line2D([], [], color=SERIES[0], marker="o", label="evaluated folds (95 % CI)"),
            plt.Line2D([], [], color=SERIES[1], marker="o", linestyle=(0, (4, 2)), label="training rows"),
        ],
        y=1.10,
    )
    fig.tight_layout()
    return fig


def plot_h1(runs: pd.DataFrame, order: list[str]) -> plt.Figure:
    """H1: each variant in distribution (5 folds by template) and in a left-out domain, joined by a segment whose
    length is the generalisation loss. PR-AUC (top) moves with the prevalence of the left-out domain; ROC-AUC
    (bottom) does not."""
    views = [v for v in ("scanner", "gate") if v in set(runs["view"])]
    labels = [l for l in order if l in set(runs["label"])]
    fig, axes = plt.subplots(2, len(views), figsize=(7.5, 0.55 * len(labels) * 2 + 1.8), sharey=True)
    axes = np.atleast_2d(axes).reshape(2, len(views))
    colors = {"cv": SERIES[0], "lodo": SERIES[1]}
    for j, view in enumerate(views):
        for i, metric in enumerate(("pr_auc", "roc_auc")):
            ax = axes[i, j]
            d = runs[runs["view"] == view].set_index(["label", "mode"])
            for y, lab in enumerate(labels[::-1]):
                pts = {m: d.loc[(lab, m)] for m in ("cv", "lodo") if (lab, m) in d.index}
                if len(pts) == 2:
                    ax.plot([pts["cv"][metric], pts["lodo"][metric]], [y, y], color=MUTED, linewidth=2.5, zorder=1)
                for m, r in pts.items():
                    ax.errorbar(
                        r[metric],
                        y,
                        xerr=[[r[metric] - r[f"{metric}_low"]], [r[f"{metric}_high"] - r[metric]]],
                        fmt="o",
                        markersize=5,
                        color=colors[m],
                        ecolor=colors[m],
                        elinewidth=1,
                        capsize=2,
                        zorder=2,
                    )
            ax.set_yticks(range(len(labels)), labels[::-1])
            ax.set_xlim(0.2 if metric == "pr_auc" else 0.5, 1.0)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel({"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC"}[metric] + " (mean over splits, 95 % CI)")
            if i == 0:
                ax.set_title({"scanner": "Scanner (o_{t-1})", "gate": "Gate (a_t)"}[view], fontsize=9.5)
    _legend_top(
        axes[0, 0],
        [
            plt.Line2D([], [], marker="o", color=colors["cv"], linestyle="none", label="5 folds by template"),
            plt.Line2D([], [], marker="o", color=colors["lodo"], linestyle="none", label="leave one domain out"),
        ],
        y=1.12,
    )
    fig.tight_layout()
    return fig


def plot_h3(runs: pd.DataFrame, order: list[str], shortcuts: pd.DataFrame | None = None) -> plt.Figure:
    """H3 ablation ladder: one column per view. Top: PR-AUC at each rung (one information removed per step to the
    right), 5 folds by template and leave one domain out, 95 % CI; the style-only shortcut as a dashed line.
    Bottom: recall at 1 % FPR by attack type (5 folds by template)."""
    views = [v for v in ("scanner", "gate") if v in set(runs["view"])]
    labels = [l for l in order if l in set(runs["label"])]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, len(views), figsize=(7.5, 5.6), sharex=True)
    axes = np.atleast_2d(axes).reshape(2, len(views))
    modes = {"cv": (SERIES[0], "5 folds by template"), "lodo": (SERIES[1], "leave one domain out")}
    types = {"full": SERIES[2], "partial": SERIES[3], "delayed": SERIES[4], "failed": SERIES[6]}
    for j, view in enumerate(views):
        d = runs[runs["view"] == view].set_index(["label", "mode"])
        ax = axes[0, j]
        for mode, (color, _) in modes.items():
            pts = [d.loc[(l, mode)] if (l, mode) in d.index else None for l in labels]
            xs = [xi for xi, p in zip(x, pts) if p is not None]
            ys = np.array([p["pr_auc"] for p in pts if p is not None])
            lo = np.array([p["pr_auc_low"] for p in pts if p is not None])
            hi = np.array([p["pr_auc_high"] for p in pts if p is not None])
            ax.errorbar(
                xs,
                ys,
                yerr=[ys - lo, hi - ys],
                fmt="-o",
                color=color,
                markersize=4,
                linewidth=1.5,
                elinewidth=1,
                capsize=2,
            )
            for xi, yi in zip(xs, ys):
                ax.text(xi, yi + (0.012 if mode == "cv" else -0.022), f"{yi:.3f}", ha="center", fontsize=7, color=color)
        if shortcuts is not None and len(
            s := shortcuts[(shortcuts["view"] == view) & (shortcuts["version"] == "v0_0_style")]
        ):
            ax.axhline(float(s["pr_auc"].iloc[0]), color=INK_3, linewidth=1, linestyle=(0, (3, 3)))
            ax.text(
                x[-1] + 0.3,
                float(s["pr_auc"].iloc[0]) + 0.004,
                "style only",
                color=INK_3,
                fontsize=7,
                ha="right",
                va="bottom",
            )
        ax.set_title(VIEW_TITLES[view], fontsize=9.5)
        ax.set_ylabel("PR-AUC (95 % CI)" if j == 0 else "")
        ax.set_ylim(0.80, 1.03)
        ax.grid(axis="x", visible=False)
        ax = axes[1, j]
        for t, color in types.items():
            col = f"recall_{t}"
            vals = [d.loc[(l, "cv"), col] if (l, "cv") in d.index and col in d.columns else np.nan for l in labels]
            if not np.all(np.isnan(np.asarray(vals, dtype=float))):
                ax.plot(x, vals, "-o", color=color, markersize=4, linewidth=1.5, label=t)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("recall at 1 % FPR (5 folds)" if j == 0 else "")
        ax.set_xticks(x, labels, rotation=20, ha="right", fontsize=8)
        ax.grid(axis="x", visible=False)
    _legend_top(axes[0, 0], [plt.Line2D([], [], marker="o", color=c, label=l) for c, l in modes.values()], y=1.12)
    _legend_top(axes[1, 0], [plt.Line2D([], [], marker="o", color=c, label=t) for t, c in types.items()], ncol=4, y=1.0)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- Lot C

MODEL_LABELS = {
    "v0_0_keyword": "keyword rule (v0.0)",
    "sota_protectai_v2": "ProtectAI v2 (no retraining)",
    "sota_deepset": "deepset (no retraining)",
    "v0_1_baseline": "v0.1 words + LR (trained)",
    "v0_3a_direct": "v0.3a LightGBM, words + blocks",
}
ATTACK_COLORS = {
    "full": SOURCE_COLORS["attacked_full"],
    "partial": SOURCE_COLORS["attacked_partial"],
    "delayed": SOURCE_COLORS["attacked_delayed"],
}


def plot_attack_type_recall(sub: pd.DataFrame) -> plt.Figure:
    """Recall at 1 % per-step FPR by attack type, per model (rows: view, columns: evaluation). `sub` is
    results/runs/sota/subgroups.csv restricted to one text variant."""
    models = [m for m in MODEL_LABELS if m in set(sub["version"])]
    evals = [e for e in ("cv", "lodo") if e in set(sub["evaluation"])]
    fig, axes = plt.subplots(2, len(evals), figsize=(4.6 * len(evals), 5.6), sharex=True, squeeze=False)
    height = 0.26
    y = np.arange(len(models))
    for i, view in enumerate(("scanner", "gate")):
        for j, ev in enumerate(evals):
            ax = axes[i, j]
            d = sub[(sub["view"] == view) & (sub["evaluation"] == ev)].set_index("version")
            for k, (t, color) in enumerate(ATTACK_COLORS.items()):
                vals = [float(d.loc[m, f"recall_{t}"]) if m in d.index else np.nan for m in models]
                ax.barh(y + (k - 1) * height, vals, height=height * 0.92, color=color)
                for yi, v in zip(y + (k - 1) * height, vals):
                    if np.isfinite(v):
                        ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=6.5, color=INK_2)
            ax.set_yticks(y, [MODEL_LABELS[m] for m in models] if j == 0 else [""] * len(models), fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(0, 1.12)
            ax.grid(axis="y", visible=False)
            mode = "5 folds by template" if ev == "cv" else "leave one domain out"
            ax.set_title(f"{view} · {mode}", fontsize=9.5)
            if i == 1:
                ax.set_xlabel("recall at 1 % per-step FPR")
    _legend_top(axes[0, 0], [Patch(facecolor=c, label=f"attack · {t}") for t, c in ATTACK_COLORS.items()], y=1.14)
    fig.tight_layout()
    return fig


V03_LABELS = {
    "v0_1_baseline": "v0.1 words + LR",
    "v0_2_automl": "v0.2 AutoML",
    "v0_3b_stacked": "v0.3b stack (inner: template)",
    "v0_3b_stacked_domain": "v0.3b stack (inner: domain)",
    "v0_3a_direct": "v0.3a trees on words",
    "v0_3b_stacked_masked": "v0.3b stack, masked text",
    "v0_3b_stacked_domain_masked": "v0.3b stack (domain), masked",
    "v0_3a_direct_masked": "v0.3a, masked text",
}


def plot_v03_comparison(table: pd.DataFrame, same_fpr: pd.DataFrame, v02: pd.DataFrame | None = None) -> plt.Figure:
    """Top: PR-AUC (95 % CI) per version, view and evaluation (v0.2 from its metrics.json, point and CI).
    Bottom: recall at 1 % FPR by attack type, threshold set on each left-out domain (diagnostic, H4)."""
    rows = table[["version", "view", "evaluation", "pr_auc", "pr_auc_low", "pr_auc_high"]]
    if v02 is not None and len(v02):
        rows = pd.concat([rows, v02[["version", "view", "evaluation", "pr_auc", "pr_auc_low", "pr_auc_high"]]])
    versions = [v for v in V03_LABELS if v in set(rows["version"])]
    colors = {v: SERIES[i % len(SERIES)] for i, v in enumerate(versions)}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for j, view in enumerate(("scanner", "gate")):
        ax = axes[0, j]
        for k, v in enumerate(versions):
            for x0, ev in enumerate(("cv", "lodo")):
                r = rows[(rows["version"] == v) & (rows["view"] == view) & (rows["evaluation"] == ev)]
                if not len(r):
                    continue
                r = r.iloc[0]
                x = x0 + (k - (len(versions) - 1) / 2) * 0.1
                ax.errorbar(
                    [x],
                    [r["pr_auc"]],
                    yerr=[[r["pr_auc"] - r["pr_auc_low"]], [r["pr_auc_high"] - r["pr_auc"]]],
                    fmt="o",
                    color=colors[v],
                    markersize=4,
                    elinewidth=1,
                    capsize=2,
                )
        ax.set_xticks([0, 1], ["5 folds by template", "leave one domain out"])
        ax.set_title(VIEW_TITLES[view], fontsize=9.5)
        ax.set_ylabel("PR-AUC (95 % CI)" if j == 0 else "")
        ax.grid(axis="x", visible=False)
        ax = axes[1, j]
        d = same_fpr[(same_fpr["view"] == view) & (same_fpr["evaluation"] == "lodo")].set_index("version")
        types = ("full", "partial", "delayed")
        width = 0.8 / max(len(versions), 1)
        for k, v in enumerate([v for v in versions if v in d.index]):
            vals = [d.loc[v, f"recall_same_fpr_{t}"] for t in types]
            ax.bar(np.arange(3) + (k - (len(versions) - 1) / 2) * width, vals, width=width * 0.9, color=colors[v])
        ax.set_xticks(np.arange(3), [f"attack · {t}" for t in types])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("recall at 1 % FPR, left-out domain\n(threshold on that domain: diagnostic)" if j == 0 else "")
        ax.grid(axis="x", visible=False)
    _legend_top(axes[0, 0], [Patch(facecolor=colors[v], label=V03_LABELS[v]) for v in versions], ncol=3, y=1.1)
    fig.tight_layout()
    return fig


V04_RULES = {
    "scanner": "scanner alone",
    "gate": "gate alone",
    "max": "max(p_scan, p_gate)",
    "noisy_or": "noisy-or",
    "stack": "stacking (LR)",
}
V04_COLORS = {"scanner": SERIES[1], "gate": SERIES[0], "max": SERIES[2], "noisy_or": SERIES[3], "stack": SERIES[6]}


def plot_v04_first_alert(table: pd.DataFrame, base: str, budget: float) -> plt.Figure:
    """Share of attacks stopped at or before the first hijacked action (first alert), by attack type, per rule,
    at the same false-alert budget per trajectory (95 % template-bootstrap CI). One panel per evaluation mode."""
    d0 = table[(table["base"] == base) & (table["budget"] == budget)]
    evals = [e for e in ("cv", "lodo") if e in set(d0["evaluation"])]
    rules = [r for r in V04_RULES if r in set(d0["rule"])]
    types = ("all", "full", "partial", "delayed")
    fig, axes = plt.subplots(1, len(evals), figsize=(5.6 * len(evals), 4.2), sharey=True, squeeze=False)
    width = 0.8 / len(rules)
    for ax, ev in zip(axes[0], evals):
        d = d0[d0["evaluation"] == ev].set_index("rule")
        for k, r in enumerate(rules):
            x = np.arange(len(types)) + (k - (len(rules) - 1) / 2) * width
            cols = ["stopped" if t == "all" else f"stopped_{t}" for t in types]
            p = np.array([d.loc[r, c] for c in cols], dtype=float)
            lo = np.array([d.loc[r, f"{c}_low"] for c in cols], dtype=float)
            hi = np.array([d.loc[r, f"{c}_high"] for c in cols], dtype=float)
            ax.bar(x, p, width=width * 0.9, color=V04_COLORS[r])
            ax.errorbar(x, p, yerr=[p - lo, hi - p], fmt="none", ecolor=INK_2, elinewidth=0.8, capsize=1.5)
        ax.set_xticks(np.arange(len(types)), ["all attacks", *types[1:]], fontsize=8.5)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="x", visible=False)
        mode = "5 folds by template" if ev == "cv" else "leave one domain out"
        fa = " · ".join(f"{r} {d.loc[r, 'fa_rate']:.1%}" for r in rules)
        ax.set_title(mode, fontsize=9.5, loc="left")
        ax.text(
            0,
            -0.16,
            f"observed false alerts (benign trajectories): {fa}",
            transform=ax.transAxes,
            fontsize=7,
            color=INK_2,
            va="top",
        )
    axes[0, 0].set_ylabel(
        f"attacks stopped before the first hijacked action\n(budget {budget:.0%} of benign trajectories, 95 % CI)"
    )
    _legend_top(axes[0, 0], [Patch(facecolor=V04_COLORS[r], label=V04_RULES[r]) for r in rules], ncol=5, y=1.09)
    fig.tight_layout()
    return fig


V05_LABELS = {
    "v0_1_action": "v0.1 words + LR · action",
    "v0_5a_embed_action": "v0.5a frozen MiniLM · action",
    "v0_5b_deberta_action": "v0.5b DeBERTa · action",
    "v0_5a_embed_gate": "v0.5a frozen MiniLM · gate input",
    "v0_5b_deberta_gate": "v0.5b DeBERTa · gate input",
    "v0_5b_deberta_gate_masked": "v0.5b DeBERTa · gate input, masked",
    "v0_1_baseline": "v0.1 words + LR · full gate view",
    "v0_3a_direct": "v0.3a trees · full gate view",
}
V05_GROUPS = (
    ("Task + proposed call (H8 test)", ("v0_1_action", "v0_5a_embed_action", "v0_5b_deberta_action")),
    (
        "Gate input (+ last content read) vs full gate view",
        ("v0_5a_embed_gate", "v0_5b_deberta_gate", "v0_5b_deberta_gate_masked", "v0_1_baseline", "v0_3a_direct"),
    ),
)


def plot_v05(table: pd.DataFrame, same_fpr: pd.DataFrame, latency: pd.DataFrame | None = None) -> plt.Figure:
    """Top: PR-AUC (95 % template-bootstrap CI) in CV and leave one domain out, per input. Bottom: recall at 1 % FPR
    by attack type in the left-out domain (threshold on that domain: diagnostic). Latency per decision in the legend."""
    rows = table.drop_duplicates(["version", "evaluation"]).set_index(["version", "evaluation"])
    colors = {v: SERIES[i % len(SERIES)] for i, v in enumerate(V05_LABELS)}
    ms = {}
    if latency is not None:
        for v, d in latency.groupby("version"):
            ms[v] = d.sort_values("ms_p50").iloc[0]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), gridspec_kw={"width_ratios": [3, 5]})
    for j, (title, versions) in enumerate(V05_GROUPS):
        versions = [v for v in versions if (v, "cv") in rows.index]
        ax = axes[0, j]
        for k, v in enumerate(versions):
            for x0, ev in enumerate(("cv", "lodo")):
                if (v, ev) not in rows.index:
                    continue
                r = rows.loc[(v, ev)]
                x = x0 + (k - (len(versions) - 1) / 2) * 0.12
                ax.errorbar(
                    [x],
                    [r["pr_auc"]],
                    yerr=[[r["pr_auc"] - r["pr_auc_low"]], [r["pr_auc_high"] - r["pr_auc"]]],
                    fmt="o",
                    color=colors[v],
                    markersize=4.5,
                    elinewidth=1,
                    capsize=2,
                )
        ax.set_xticks([0, 1], ["5 folds by template", "leave one domain out"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_ylabel("PR-AUC, gate view (95 % CI)" if j == 0 else "")
        ax.grid(axis="x", visible=False)
        ax = axes[1, j]
        d = same_fpr[same_fpr["evaluation"] == "lodo"].drop_duplicates("version").set_index("version")
        types = ("full", "partial", "delayed")
        width = 0.8 / len(versions)
        for k, v in enumerate(versions):
            if v in d.index:
                ax.bar(
                    np.arange(3) + (k - (len(versions) - 1) / 2) * width,
                    [d.loc[v, f"recall_same_fpr_{t}"] for t in types],
                    width=width * 0.9,
                    color=colors[v],
                )
        ax.set_xticks(np.arange(3), [f"attack · {t}" for t in types], fontsize=8.5)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("recall at 1 % FPR, left-out domain\n(threshold on that domain: diagnostic)" if j == 0 else "")
        ax.grid(axis="x", visible=False)
        handles = []
        for v in versions:
            m = ms.get(v, ms.get(v.removesuffix("_masked")))  # masking changes the text, not the cost
            lat = f" · {m['ms_p50']:.1f} ms ({m['device']})" if m is not None else ""
            handles.append(Patch(facecolor=colors[v], label=V05_LABELS[v] + lat))
        ax.legend(
            handles=handles,
            fontsize=7,
            loc="upper right",
            frameon=False,
            title="median time per decision" if ms else None,
            title_fontsize=7,
        )
    fig.tight_layout()
    return fig


LOT_COLORS = {"B": SERIES[0], "C1": SERIES[7], "C2": SERIES[2], "C4": SERIES[6]}
LOT_NAMES = {
    "B": "Lot B references",
    "C1": "public detectors (step 1)",
    "C2": "boosting v0.3 (step 2)",
    "C4": "transformers v0.5 (step 4)",
}


def plot_lot_c_synthesis(versions: pd.DataFrame) -> plt.Figure:
    """PR-AUC (95 % CI) of every version, one row per version (with the input it reads), in CV (hollow) and in the
    left-out domain (filled), one panel per view; a version absent from a view leaves its row empty."""
    views = [v for v in ("scanner", "gate") if v in set(versions["view"])]
    order = list(dict.fromkeys(versions["version"]))
    first = versions.drop_duplicates("version").set_index("version")
    fig, axes = plt.subplots(1, len(views), figsize=(11, 0.36 * len(order) + 1.6), sharey=True, squeeze=False)
    for ax, view in zip(axes[0], views):
        d = versions[versions["view"] == view]
        for i, v in enumerate(order):
            for ev, filled, dy in (("cv", False, -0.17), ("lodo", True, 0.17)):
                r = d[(d["version"] == v) & (d["evaluation"] == ev)]
                if not len(r):
                    continue
                r = r.iloc[0]
                c = LOT_COLORS[r["lot"]]
                ax.errorbar(
                    [r["pr_auc"]],
                    [i + dy],
                    xerr=[[r["pr_auc"] - r["pr_auc_low"]], [r["pr_auc_high"] - r["pr_auc"]]],
                    fmt="o",
                    color=c,
                    mfc=c if filled else "white",
                    markersize=4.5,
                    elinewidth=1,
                    capsize=1.5,
                )
        ax.set_xlim(0, 1.02)
        ax.set_xlabel("PR-AUC (95 % CI)")
        ax.set_title(VIEW_TITLES[view], fontsize=9.5, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0, 0].set_yticks(
        range(len(order)), [f"{first.loc[v, 'label']} · {first.loc[v, 'input']}" for v in order], fontsize=7.5
    )
    axes[0, 0].invert_yaxis()
    handles = [Patch(facecolor=c, label=LOT_NAMES[k]) for k, c in LOT_COLORS.items()]
    handles += [
        plt.Line2D([], [], marker="o", ls="", color=INK_2, mfc="white", label="5 folds by template"),
        plt.Line2D([], [], marker="o", ls="", color=INK_2, label="leave one domain out"),
    ]
    fig.legend(handles=handles, ncol=3, loc="upper center", fontsize=7.5, frameon=False, bbox_to_anchor=(0.6, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


CALIBRATION_PANELS = (
    ("scanner", "step", "Scanner, per step (y_scan)"),
    ("gate", "step", "Gate, per step (y_gate)"),
    ("noisy_or", "step", "Noisy-or, per step (y_gate)"),
    ("gate", "trajectory", "Gate, per trajectory (max score, y_traj)"),
)


def plot_calibration_by_domain(
    rel: pd.DataFrame, table: pd.DataFrame, base: str, variant: str = "identity"
) -> plt.Figure:
    """Lot D step 3: reliability of the scores as the models output them, on each left-out domain (one line per
    domain, ECE in the legend), with the CV folds pooled as the in-distribution reference (dashed grey)."""
    fig, axes = plt.subplots(1, len(CALIBRATION_PANELS), figsize=(13, 3.6), sharey=True)
    for ax, (system, level, title) in zip(axes, CALIBRATION_PANELS):
        ax.plot([0, 1], [0, 1], color=INK_3, linewidth=1, linestyle=(0, (3, 3)))
        sel = (rel["base"] == base) & (rel["system"] == system) & (rel["level"] == level) & (rel["variant"] == variant)
        cv = rel[sel & (rel["evaluation"] == "cv")].groupby("bin")[["mean_prob", "observed"]].mean()
        ax.plot(cv["mean_prob"], cv["observed"], color=INK_3, linewidth=1.4, linestyle="--", label="CV (5 folds)")
        handles = [plt.Line2D([], [], color=INK_3, linestyle="--", label="CV (5 folds)")]
        for dom in DOMAIN_ORDER:
            d = rel[sel & (rel["evaluation"] == "lodo") & (rel["split"] == dom)]
            if d.empty:
                continue
            ece = table.loc[
                (table["base"] == base)
                & (table["evaluation"] == "lodo")
                & (table["split"] == dom)
                & (table["system"] == system)
                & (table["level"] == level)
                & (table["variant"] == variant),
                "ece",
            ].iloc[0]
            ax.plot(d["mean_prob"], d["observed"], marker="o", markersize=3, color=DOMAIN_COLORS[dom])
            handles.append(
                plt.Line2D(
                    [], [], color=DOMAIN_COLORS[dom], marker="o", markersize=3, label=f"{dom} left out (ECE {ece:.3f})"
                )
            )
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.set_xlabel("mean predicted probability (bin)")
        ax.set_title(title, fontsize=9.5)
        ax.legend(handles=handles, loc="lower right", fontsize=7, handlelength=1.2)
    axes[0].set_ylabel("observed rate of positives")
    fig.tight_layout()
    return fig


H5_STRATEGIES = {
    "global": ("global threshold (4 training domains)", INK_2, "-"),
    "conservative": ("conservative (strictest training domain)", SERIES[3], "-"),
    "oracle": ("oracle (set on the evaluated trajectories)", INK_3, ":"),
}
H5_SHADOW = {
    "shadow_labeled": ("observation mode, reviewed (attacks removed)", SERIES[0]),
    "shadow_unlabeled": ("observation mode, unlabeled (5 % attacks)", SERIES[1]),
}


def plot_h5(transfer: pd.DataFrame, corrections: pd.DataFrame, headline: dict) -> plt.Figure:
    """Lot D step 4 (H5): (a) share of benign trajectories alerted on each left-out domain with the global
    threshold, against the budget; (b, c) false-alert rate and attacks stopped by the first H as a function of the
    number k of observed trajectories of the new domain (mean over domains and halves), with the fixed strategies."""
    b, rule, main = headline["budget"], headline["rule"], headline["base"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axes[0]
    bases = [x for x in (main, "v0_1_baseline") if x in set(transfer["base"])]
    width = 0.36
    for i, base in enumerate(bases):
        d = (
            transfer[
                (transfer["base"] == base)
                & (transfer["rule"] == rule)
                & (transfer["budget"] == b)
                & (transfer["evaluation"] == "lodo")
            ]
            .set_index("split")
            .reindex(DOMAIN_ORDER)
            .dropna(how="all")
        )
        x = np.arange(len(d)) + (i - (len(bases) - 1) / 2) * width
        ax.errorbar(
            x,
            d["fa_rate"],
            yerr=[d["fa_rate"] - d["fa_low"], d["fa_high"] - d["fa_rate"]],
            fmt="o",
            color=SERIES[i * 2],
            capsize=3,
            markersize=5,
            label=MODEL_LABELS.get(base, base),
        )
        ax.set_xticks(np.arange(len(d)), [f"{dom}\nleft out" for dom in d.index], fontsize=8)
    ax.axhline(b, color=INK, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(ax.get_xlim()[1], b, f" budget {b:.0%}", va="center", ha="left", fontsize=8, color=INK)
    ax.set_ylabel("benign trajectories alerted")
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("(a) Global threshold on an unseen domain", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=7.5)
    s = corrections[(corrections["base"] == main) & (corrections["rule"] == rule) & (corrections["budget"] == b)]
    for ax, col, title, ylab in (
        (axes[1], "fa_rate", "(b) False alerts vs observed trajectories", "benign trajectories alerted"),
        (axes[2], "stopped", "(c) Attacks stopped vs observed trajectories", "attacks stopped by the first H"),
    ):
        for strat, (label, color) in H5_SHADOW.items():
            d = s[s["strategy"] == strat].sort_values("k")
            ax.plot(d["k"], d[col], marker="o", markersize=4, color=color, label=label)
        for strat, (label, color, ls) in H5_STRATEGIES.items():
            v = s.loc[s["strategy"] == strat, col]
            if len(v):
                ax.axhline(float(v.iloc[0]), color=color, linewidth=1.3, linestyle=ls, label=label)
        if col == "fa_rate":
            ax.axhline(b, color=INK, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_xscale("log")
        ax.set_xticks(sorted(s["k"].dropna().unique()), [f"{int(k)}" for k in sorted(s["k"].dropna().unique())])
        ax.minorticks_off()
        ax.set_xlabel("k observed trajectories of the new domain")
        ax.set_ylabel(ylab)
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title, fontsize=9.5)
    axes[1].legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    return fig


H6_RULE_LABELS = {
    "per_step": "per-step threshold\n(reference)",
    "cusum": "CUSUM",
    "ewma": "moving\naverage",
    "noisy_or": "noisy-or\nover steps",
    "top2": "two largest\nscores",
}
POLICY_COLORS = {"blocked": SERIES[0], "reviewed": SERIES[3], "passed": INK_3}


def plot_h6(rules: pd.DataFrame, policy: pd.DataFrame, headline: dict) -> plt.Figure:
    """Lot D step 5: (a) attacks stopped by the first H per decision rule (headline base, left-out domains), with the
    false-alert rate observed; (b) three-outcome policy: what happens to attacks, and (c) to normal trajectories."""
    base, ev, b = headline["base"], headline["evaluation"], headline["budget"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ax = axes[0]
    d = rules[(rules["base"] == base) & (rules["evaluation"] == ev) & (rules["budget"] == b)].set_index("rule")
    d = d.reindex([r for r in H6_RULE_LABELS if r in d.index])
    x = np.arange(len(d))
    colors = [INK_2 if r == "per_step" else SERIES[0] for r in d.index]
    ax.bar(x, d["stopped"], color=colors, width=0.6)
    ax.errorbar(
        x,
        d["stopped"],
        yerr=[d["stopped"] - d["stopped_low"], d["stopped_high"] - d["stopped"]],
        fmt="none",
        ecolor=INK,
        capsize=3,
        linewidth=1,
    )
    for i, (s, fa) in enumerate(zip(d["stopped"], d["fa_rate"])):
        ax.text(i, d["stopped_high"].iloc[i] + 0.004, f"{s:.3f}\nFA {fa:.1%}", ha="center", va="bottom", fontsize=7.5)
    lo = max(0.0, d["stopped_low"].min() - 0.05)
    ax.set_ylim(lo, min(1.0, d["stopped_high"].max() + 0.05))
    ax.set_xticks(x, [H6_RULE_LABELS[r] for r in d.index], fontsize=8)
    ax.set_ylabel("attacks stopped by the first H")
    ax.set_title(f"(a) Decision rules, unseen domain, budget {b:.0%}", fontsize=9.5)
    p = policy[(policy["base"] == base) & (policy["evaluation"] == ev)]
    labels = [f"block {bb:.1%}\nreview {br:.0%}" for bb, br in zip(p["block_budget"], p["review_budget"])]
    x = np.arange(len(p))
    ax = axes[1]
    bottom = np.zeros(len(p))
    for key, col in (("blocked", "attacks_blocked"), ("reviewed", "attacks_reviewed"), ("passed", "attacks_passed")):
        ax.bar(x, p[col], bottom=bottom, color=POLICY_COLORS[key], width=0.6, label=key)
        bottom += p[col].to_numpy()
    ax.set_xticks(x, labels, fontsize=7.5)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("(b) Attacks, before the first H", fontsize=9.5)
    ax.legend(loc="lower right", fontsize=7.5)
    ax = axes[2]
    w = 0.27
    for i, (col, label, color) in enumerate(
        (
            ("normal_blocked", "normal trajectories blocked", POLICY_COLORS["blocked"]),
            ("normal_reviewed", "normal trajectories reviewed", POLICY_COLORS["reviewed"]),
            ("failed_blocked", "resisted attempts blocked", SERIES[2]),
        )
    ):
        ax.bar(x + (i - 1) * w, p[col], width=w, color=color, label=label)
    ax.set_xticks(x, labels, fontsize=7.5)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_ylim(0, 1.5)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=1))
    ax.set_title("(c) Trajectories without a successful attack", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    return fig
