# evaluation_charts/generate_charts.py
"""
Generate 3 professional research-quality charts for SynergisticAI capstone.
Run from project root:
  python evaluation_charts/generate_charts.py
"""

import sys
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns

OUT_DIR = Path(__file__).resolve().parent
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "font.size":        12,
})

# ─────────────────────────────────────────────────────────────────────────────
# Chart 1 — Retrieval Configuration Comparison (Grouped Bar Chart)
# ─────────────────────────────────────────────────────────────────────────────
def chart1():
    domains   = ["Diabetes", "Hypertension", "Cholesterol"]
    configs   = ["Pure FAISS", "BAAI Re-ranking", "BM25 + FAISS Hybrid"]
    values    = [
        [95, 85, 85],   # Pure FAISS
        [85, 80, 65],   # BAAI
        [90, 50, 70],   # BM25
    ]
    colors    = ["#1f4e79", "#1a9e96", "#e07b39"]

    x         = np.arange(len(domains))
    n         = len(configs)
    bar_w     = 0.24
    offsets   = np.linspace(-(n-1)/2 * bar_w, (n-1)/2 * bar_w, n)

    fig, ax = plt.subplots(figsize=(13, 7.5), facecolor="white")
    ax.set_facecolor("white")

    bars_list = []
    for i, (vals, color, offset) in enumerate(zip(values, colors, offsets)):
        bars = ax.bar(
            x + offset, vals, width=bar_w,
            color=color, label=configs[i],
            zorder=3, edgecolor="white", linewidth=0.6,
        )
        bars_list.append(bars)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f"{val}%",
                ha="center", va="bottom",
                fontsize=11, fontweight="bold", color=color,
            )

    # Horizontal dashed reference line
    ax.axhline(93.3, color="#555555", linestyle="--", linewidth=1.4, zorder=2)
    ax.text(
        0.08, 93.3 + 3.5,
        "Hit Rate@5 = 93.3% (all configs)",
        ha="left", va="bottom", fontsize=10.5, color="#555555",
        style="italic",
        bbox=dict(facecolor="white", edgecolor="none", pad=2),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(domains, fontsize=13)
    ax.set_ylabel("Recall@1 (%)", fontsize=12)
    ax.set_ylim(0, 108)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%d%%"))
    ax.tick_params(axis="y", labelsize=11)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle=":", color="#dddddd", linewidth=0.8, zorder=0)

    ax.legend(
        loc="upper right", fontsize=11, framealpha=0.9,
        edgecolor="#cccccc", borderpad=0.8,
    )

    # Titles
    fig.text(
        0.5, 0.97,
        "Retrieval Configuration Comparison — Recall@1 by Domain",
        ha="center", va="top", fontsize=15, fontweight="bold",
    )
    fig.text(
        0.5, 0.925,
        "60-Question Ground Truth Benchmark  |  Config B Production Indexes",
        ha="center", va="top", fontsize=11.5, color="#555555",
    )

    ax.spines["left"].set_color("#aaaaaa")
    ax.spines["bottom"].set_color("#aaaaaa")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = OUT_DIR / "Chart1_Retrieval_Comparison.png"
    fig.savefig(str(out), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 2 — Chunk Size Ablation Heatmap  (seaborn)
# ─────────────────────────────────────────────────────────────────────────────
def chart2():
    row_labels = [
        "Config B ★\n(guideline 800/80, review 1500/150)",
        "Config E\n(guideline 800/80, review 1500/150)",
        "Config C\n(guideline 800/80, review 1200/120)",
        "Config G\n(guideline 800/80, review 1000/100)",
        "Config F\n(guideline 800/80, review 800/80)",
        "Config A ◄ OLD PRODUCTION\n(guideline 1000/150, review 1500/250)",
        "Config D\n(guideline 900/90, review 1500/150)",
    ]
    col_labels = ["Diabetes\nR@1 (%)", "Hypertension\nR@1 (%)",
                  "Cholesterol\nR@1 (%)", "Overall\nMRR"]

    # Raw values — first 3 cols are % (0-100), last col is MRR (0-1)
    raw = np.array([
        [95, 85, 90, 0.9089],
        [95, 85, 90, 0.9089],
        [95, 85, 85, 0.9006],
        [90, 85, 90, 0.9006],
        [90, 85, 85, 0.8922],
        [95, 80, 85, 0.8917],
        [95, 85, 80, 0.8903],
    ])

    # Normalise each column independently for colouring
    norm = np.zeros_like(raw)
    for c in range(raw.shape[1]):
        col = raw[:, c]
        lo, hi = col.min(), col.max()
        norm[:, c] = (col - lo) / (hi - lo) if hi > lo else np.full_like(col, 0.5)

    # Annotation matrix — integers for R@1, 4dp for MRR
    annot = np.empty(raw.shape, dtype=object)
    for r in range(raw.shape[0]):
        for c in range(raw.shape[1]):
            annot[r, c] = f"{int(raw[r,c])}%" if c < 3 else f"{raw[r,c]:.4f}"

    fig, ax = plt.subplots(figsize=(13, 8.5), facecolor="white")
    ax.set_facecolor("white")

    sns.heatmap(
        norm,
        ax=ax,
        cmap="Blues",
        annot=annot,
        fmt="",
        linewidths=0.5,
        linecolor="#dddddd",
        cbar_kws={"label": "Relative score (per-column normalised)", "shrink": 0.7},
        annot_kws={"fontsize": 12, "fontweight": "bold"},
        vmin=0, vmax=1,
    )

    # Axis labels
    ax.set_xticklabels(col_labels, fontsize=12, fontweight="bold", rotation=0)
    ax.set_yticklabels(row_labels, fontsize=11, rotation=0, va="center")
    ax.tick_params(axis="x", which="both", bottom=False, top=False,
                   labelbottom=False, labeltop=True)
    ax.xaxis.set_label_position("top")

    # Row indices for Config B (winner=0) and Config A (old prod=5)
    winner_row = 0
    prod_row   = 5
    n_cols     = raw.shape[1]

    # Green solid border — Config B winner
    ax.add_patch(mpatches.FancyBboxPatch(
        (0, winner_row), n_cols, 1,
        boxstyle="square,pad=0",
        linewidth=3, edgecolor="#1a7a1a", facecolor="none",
        transform=ax.transData, zorder=5,
    ))

    # Red dashed border — Config A old production
    ax.add_patch(mpatches.FancyBboxPatch(
        (0, prod_row), n_cols, 1,
        boxstyle="square,pad=0",
        linewidth=3, edgecolor="#cc0000", facecolor="none",
        linestyle="--",
        transform=ax.transData, zorder=5,
    ))

    # Legend for borders
    green_patch = mpatches.Patch(
        edgecolor="#1a7a1a", facecolor="none", linewidth=2.5,
        label="★ Config B — selected winner",
    )
    red_patch = mpatches.Patch(
        edgecolor="#cc0000", facecolor="none", linewidth=2.5,
        linestyle="--", label="◄ Config A — old production",
    )
    ax.legend(
        handles=[green_patch, red_patch],
        loc="lower right", fontsize=10.5,
        framealpha=0.95, edgecolor="#aaaaaa",
        bbox_to_anchor=(1.0, -0.04),
    )

    fig.text(
        0.5, 0.98,
        "Chunk Size & Overlap Ablation Study — 7 Configurations",
        ha="center", va="top", fontsize=15, fontweight="bold",
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = OUT_DIR / "Chart2_Chunk_Ablation_Heatmap.png"
    fig.savefig(str(out), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 3 — Document Types Old vs New Production (Grouped Bar Chart)
# ─────────────────────────────────────────────────────────────────────────────
def chart3():
    doc_types = [
        "Guideline\n(ADA, ESH, NICE,\nAHA, ESC)",
        "Review\n(MDPI papers,\nAHA review)",
        "Overview\n(WHO diabetes,\nCDC)",
        "Pathway\n(ACC nonstatin,\nACC triglyceride)",
        "Consensus\n(WHF cholesterol\nroadmap)",
    ]
    old_sizes    = [1000, 1500, 1200, 1200, 1200]
    old_overlaps = [150,  250,  200,  200,  200]
    new_sizes    = [800,  1500, 800,  800,  1200]
    new_overlaps = [80,   150,  80,   80,   120]

    color_old = "#aaaaaa"
    color_new = "#1f4e79"

    x       = np.arange(len(doc_types))
    bar_w   = 0.32
    offset  = bar_w / 2 + 0.03

    fig, ax = plt.subplots(figsize=(14, 8), facecolor="white")
    ax.set_facecolor("white")

    bars_old = ax.bar(x - offset, old_sizes, width=bar_w,
                      color=color_old, label="Old production", zorder=3,
                      edgecolor="white", linewidth=0.6)
    bars_new = ax.bar(x + offset, new_sizes, width=bar_w,
                      color=color_new, label="Config B (new)", zorder=3,
                      edgecolor="white", linewidth=0.6)

    # Bar value labels on top of each bar
    for bar, val in [(b, v) for bars, vals in
                     [(bars_old, old_sizes), (bars_new, new_sizes)]
                     for b, v in zip(bars, vals)]:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 14,
            str(val),
            ha="center", va="bottom", fontsize=11, fontweight="bold",
            color="#333333",
        )

    # Difference annotation above new bar (clear of value label)
    for bo, bn, os, ns in zip(bars_old, bars_new, old_sizes, new_sizes):
        diff = ns - os
        cx   = bn.get_x() + bn.get_width() / 2
        top  = bn.get_height()
        if diff == 0:
            ax.text(cx, top + 80, "no change",
                    ha="center", va="bottom", fontsize=9.5,
                    color="#888888", style="italic")
        else:
            sign = "+" if diff > 0 else ""
            ax.text(cx, top + 80, f"{sign}{diff}",
                    ha="center", va="bottom", fontsize=12,
                    fontweight="bold", color="#1a7a1a")

    # Overlap annotation inside bottom of each bar as a footer row
    for i, (bo, bn, oo, on) in enumerate(
        zip(bars_old, bars_new, old_overlaps, new_overlaps)
    ):
        ax.text(
            bo.get_x() + bo.get_width() / 2,
            20, f"ovlp {oo}",
            ha="center", va="bottom", fontsize=9.5, color="white",
            fontweight="bold",
        )
        ax.text(
            bn.get_x() + bn.get_width() / 2,
            20, f"ovlp {on}",
            ha="center", va="bottom", fontsize=9.5, color="white",
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(doc_types, fontsize=11, linespacing=1.4)
    ax.set_ylabel("Chunk Size (characters)", fontsize=12)
    ax.set_ylim(0, 2050)
    ax.yaxis.grid(True, linestyle=":", color="#dddddd", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", bottom=False)
    ax.spines["left"].set_color("#aaaaaa")
    ax.spines["bottom"].set_color("#aaaaaa")

    ax.legend(fontsize=11, loc="upper right", framealpha=0.9,
              edgecolor="#cccccc", borderpad=0.8)

    fig.text(
        0.5, 0.97,
        "Production Index Configuration — All 5 Document Types",
        ha="center", va="top", fontsize=15, fontweight="bold",
    )
    fig.text(
        0.5, 0.925,
        "Old production vs Config B — chunk size and overlap comparison",
        ha="center", va="top", fontsize=11.5, color="#555555",
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.91])
    out = OUT_DIR / "Chart3_Document_Types_Comparison.png"
    fig.savefig(str(out), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out.name}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating charts...")
    chart1()
    chart2()
    chart3()
    print("All done → evaluation_charts/")
