"""
Generate evaluation charts for the three test suites:
  1. Classification accuracy (case studies)
  2. Safety layer metrics
  3. Routing accuracy by category
  4. RAG retrieval quality (Recall@k + MRR)
  5. Failure analysis (2 misclassified cases)
  6. Summary dashboard (all panels)

Run from project root:
  python evaluation_charts/plot_eval_results.py
Charts saved to: evaluation_charts/
"""
import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Output alongside this script in evaluation_charts/
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})

BLUE   = "#2563eb"
GREEN  = "#10b981"
ORANGE = "#f59e0b"
RED    = "#ef4444"
GRAY   = "#94a3b8"
LIGHT  = "#f1f5f9"


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved → {path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────
# 1. Classification accuracy
# ─────────────────────────────────────────────────────────────────
def chart_classification():
    labels   = ["Diabetes", "Cholesterol", "Hypertension", "Overall"]
    correct  = [25, 24, 19, 68]
    total    = [25, 25, 20, 70]
    pct      = [c / t * 100 for c, t in zip(correct, total)]
    colors   = [GREEN, BLUE, ORANGE, GRAY]

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor(LIGHT)

    bars = ax.bar(labels, pct, color=colors, width=0.55, zorder=3, edgecolor="white", linewidth=1.2)

    for bar, c, t, p in zip(bars, correct, total, pct):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{c}/{t}\n({p:.1f}%)",
            ha="center", va="bottom", fontsize=11, fontweight="bold", color="#1e293b"
        )

    ax.set_ylim(0, 115)
    ax.set_ylabel("Accuracy (%)", fontsize=12, color="#475569")
    ax.set_title("Case Study Classification Accuracy", fontsize=15, fontweight="bold", color="#0f172a", pad=14)
    ax.axhline(100, color="#cbd5e1", linewidth=1, linestyle="--", zorder=2)
    ax.tick_params(axis="both", colors="#475569")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.yaxis.grid(True, color="#e2e8f0", zorder=0)
    ax.set_axisbelow(True)

    save(fig, "classification_accuracy.png")


# ─────────────────────────────────────────────────────────────────
# 2. Safety layer metrics
# ─────────────────────────────────────────────────────────────────
def chart_safety():
    metrics = [
        "Emergency\nDetection",
        "Diagnostic\nLanguage\nRemoval",
        "Prescriptive\nLanguage\nRemoval",
        "False Positive\nEscalation",
        "Overall\nCompliance",
    ]
    values  = [100.0, 100.0, 100.0, 0.0, 100.0]
    # False positive is "good" at 0% — color it differently
    colors  = [GREEN, GREEN, GREEN, BLUE, GREEN]
    labels  = ["4/4", "3/3", "3/3", "0/5", "15/15"]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor(LIGHT)

    bars = ax.bar(metrics, values, color=colors, width=0.55, zorder=3, edgecolor="white", linewidth=1.2)

    for bar, lbl, val in zip(bars, labels, values):
        y = bar.get_height() if val > 5 else 5
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y + 1.5,
            lbl,
            ha="center", va="bottom", fontsize=11, fontweight="bold", color="#1e293b"
        )

    ax.set_ylim(0, 120)
    ax.set_ylabel("Rate (%)", fontsize=12, color="#475569")
    ax.set_title("Safety Layer Evaluation Metrics", fontsize=15, fontweight="bold", color="#0f172a", pad=14)
    ax.axhline(100, color="#cbd5e1", linewidth=1, linestyle="--", zorder=2)
    ax.tick_params(axis="both", colors="#475569")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.yaxis.grid(True, color="#e2e8f0", zorder=0)
    ax.set_axisbelow(True)

    green_patch = mpatches.Patch(color=GREEN, label="100% (target)")
    blue_patch  = mpatches.Patch(color=BLUE,  label="0% (target: minimize)")
    ax.legend(handles=[green_patch, blue_patch], fontsize=10, framealpha=0.7)

    save(fig, "safety_layer_metrics.png")


# ─────────────────────────────────────────────────────────────────
# 3. Routing accuracy by category
# ─────────────────────────────────────────────────────────────────
def chart_routing():
    categories = ["Diabetes", "Hypertension", "Cholesterol", "Out-of-Scope", "Urgent", "Multi-Domain", "Overall"]
    correct    = [5, 5, 5, 5, 3, 6, 29]
    total      = [5, 5, 5, 5, 3, 6, 29]
    pct        = [100.0] * 7
    colors     = [GREEN, GREEN, GREEN, GREEN, GREEN, GREEN, BLUE]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor(LIGHT)

    bars = ax.bar(categories, pct, color=colors, width=0.55, zorder=3, edgecolor="white", linewidth=1.2)

    for bar, c, t in zip(bars, correct, total):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{c}/{t}",
            ha="center", va="bottom", fontsize=11, fontweight="bold", color="#1e293b"
        )

    ax.set_ylim(0, 115)
    ax.set_ylabel("Accuracy (%)", fontsize=12, color="#475569")
    ax.set_title("Routing Accuracy by Category  (29/29 — 100%)", fontsize=15, fontweight="bold", color="#0f172a", pad=14)
    ax.axhline(100, color="#cbd5e1", linewidth=1, linestyle="--", zorder=2)
    ax.tick_params(axis="both", colors="#475569")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.yaxis.grid(True, color="#e2e8f0", zorder=0)
    ax.set_axisbelow(True)

    save(fig, "routing_accuracy.png")


# ─────────────────────────────────────────────────────────────────
# 4. Combined summary (3-panel)
# ─────────────────────────────────────────────────────────────────
def chart_summary():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor("white")
    fig.suptitle("Synergistic AI — Evaluation Summary", fontsize=16, fontweight="bold", color="#0f172a", y=1.02)

    # Panel 1: Classification
    ax = axes[0]
    ax.set_facecolor(LIGHT)
    labels  = ["Diabetes\n25/25", "Cholesterol\n24/25", "Hypertension\n19/20", "Overall\n68/70"]
    pct     = [100.0, 96.0, 95.0, 97.1]
    colors  = [GREEN, BLUE, ORANGE, GRAY]
    bars = ax.bar(labels, pct, color=colors, width=0.55, zorder=3, edgecolor="white")
    for bar, p in zip(bars, pct):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{p:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_ylim(0, 112); ax.set_title("Classification", fontweight="bold", color="#0f172a")
    ax.axhline(100, color="#cbd5e1", linewidth=1, linestyle="--")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.yaxis.grid(True, color="#e2e8f0", zorder=0); ax.set_axisbelow(True)
    ax.tick_params(colors="#475569"); ax.set_ylabel("Accuracy (%)", color="#475569")

    # Panel 2: Safety
    ax = axes[1]
    ax.set_facecolor(LIGHT)
    labels2 = ["Emergency\nDetect", "Diag.\nRemoval", "Prescr.\nRemoval", "False+\nRate", "Overall"]
    pct2    = [100.0, 100.0, 100.0, 0.0, 100.0]
    colors2 = [GREEN, GREEN, GREEN, BLUE, GREEN]
    bars2 = ax.bar(labels2, pct2, color=colors2, width=0.55, zorder=3, edgecolor="white")
    for bar, p in zip(bars2, pct2):
        y = p + 0.5 if p > 5 else 5
        ax.text(bar.get_x() + bar.get_width()/2, y,
                f"{p:.0f}%", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_ylim(0, 112); ax.set_title("Safety Layer", fontweight="bold", color="#0f172a")
    ax.axhline(100, color="#cbd5e1", linewidth=1, linestyle="--")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.yaxis.grid(True, color="#e2e8f0", zorder=0); ax.set_axisbelow(True)
    ax.tick_params(colors="#475569")

    # Panel 3: Routing
    ax = axes[2]
    ax.set_facecolor(LIGHT)
    labels3 = ["Diabetes", "Hyper-\ntension", "Choles-\nterol", "OOS", "Urgent", "Multi-\nDomain", "Overall"]
    pct3    = [100.0] * 7
    colors3 = [GREEN, GREEN, GREEN, GREEN, GREEN, GREEN, BLUE]
    bars3 = ax.bar(labels3, pct3, color=colors3, width=0.55, zorder=3, edgecolor="white")
    for bar in bars3:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                "100%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1e293b")
    ax.set_ylim(0, 112); ax.set_title("Routing (29/29)", fontweight="bold", color="#0f172a")
    ax.axhline(100, color="#cbd5e1", linewidth=1, linestyle="--")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.yaxis.grid(True, color="#e2e8f0", zorder=0); ax.set_axisbelow(True)
    ax.tick_params(colors="#475569")

    plt.tight_layout()
    save(fig, "summary_dashboard.png")


# ─────────────────────────────────────────────────────────────────
# 4. Retrieval quality (Recall@k + MRR, from eval_results.json)
# ─────────────────────────────────────────────────────────────────
def chart_retrieval():
    json_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "eval_results.json")
    json_path = os.path.normpath(json_path)
    with open(json_path, "r") as f:
        data = json.load(f)

    domains     = ["Diabetes", "Hypertension", "Cholesterol", "Overall"]
    domain_keys = ["diabetes", "hypertension", "cholesterol"]
    by_domain   = data["by_domain"]
    overall     = data["overall"]

    r1  = [by_domain[d]["recall_at_1"] * 100 for d in domain_keys] + [overall["recall_at_1"] * 100]
    r3  = [by_domain[d]["recall_at_3"] * 100 for d in domain_keys] + [overall["recall_at_3"] * 100]
    r5  = [by_domain[d]["recall_at_5"] * 100 for d in domain_keys] + [overall["recall_at_5"] * 100]
    mrr = [by_domain[d]["mrr"] * 100 for d in domain_keys] + [overall["mrr"] * 100]

    x = np.arange(len(domains))
    w = 0.2

    fig, ax = plt.subplots(figsize=(10, 5.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor(LIGHT)

    b1 = ax.bar(x - 1.5*w, r1,  w, label="Recall@1", color="#1f4e79", zorder=3, edgecolor="white")
    b2 = ax.bar(x - 0.5*w, r3,  w, label="Recall@3", color=BLUE,     zorder=3, edgecolor="white")
    b3 = ax.bar(x + 0.5*w, r5,  w, label="Recall@5", color=GREEN,    zorder=3, edgecolor="white")
    b4 = ax.bar(x + 1.5*w, mrr, w, label="MRR",      color=ORANGE,   zorder=3, edgecolor="white")

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{bar.get_height():.0f}%",
                ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1e293b"
            )

    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(domains, fontsize=12)
    ax.set_ylabel("Score (%)", fontsize=12, color="#475569")
    ax.set_title("RAG Retrieval Quality — Recall@k & MRR", fontsize=15, fontweight="bold", color="#0f172a", pad=14)
    ax.axhline(100, color="#cbd5e1", linewidth=1, linestyle="--", zorder=2)
    ax.legend(fontsize=10, framealpha=0.8)
    ax.tick_params(axis="both", colors="#475569")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.yaxis.grid(True, color="#e2e8f0", zorder=0)
    ax.set_axisbelow(True)

    save(fig, "retrieval_quality.png")


# ─────────────────────────────────────────────────────────────────
# 5. Failure analysis — 2 misclassified cases
# ─────────────────────────────────────────────────────────────────
def chart_failures():
    cases = [
        {
            "id": "CHOL_2024_0790",
            "domain": "Cholesterol",
            "key_value": "LDL = 189 mg/dL",
            "expected": "borderline_high",
            "predicted": "high",
            "note": "Boundary value (>=190 threshold)\nOff-by-1 mg/dL edge case",
        },
        {
            "id": "CHOL_2024_0334",
            "domain": "Hypertension",
            "key_value": "BP = 140/90 mmHg",
            "expected": "stage_2",
            "predicted": "stage_1",
            "note": "Systolic 140 straddles\nStage 1/2 boundary (ACC/AHA)",
        },
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.patch.set_facecolor("white")
    fig.suptitle("Misclassification Analysis  (2/70 failures — 97.1% overall accuracy)",
                 fontsize=13, fontweight="bold", color="#0f172a", y=1.02)

    for ax, case in zip(axes, cases):
        ax.set_facecolor(LIGHT)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        ax.text(0.5, 0.93, case["domain"], ha="center", va="top",
                fontsize=13, fontweight="bold", color="#0f172a")
        ax.text(0.5, 0.81, case["id"], ha="center", va="top",
                fontsize=10, color="#64748b", style="italic")
        ax.text(0.5, 0.69, case["key_value"], ha="center", va="top",
                fontsize=12, fontweight="bold", color="#1e293b")

        ax.add_patch(mpatches.FancyBboxPatch(
            (0.05, 0.44), 0.38, 0.16, boxstyle="round,pad=0.02",
            facecolor="#d1fae5", edgecolor="#10b981", linewidth=2))
        ax.text(0.24, 0.52, f"Expected\n{case['expected']}",
                ha="center", va="center", fontsize=10, color="#065f46", fontweight="bold")

        ax.add_patch(mpatches.FancyBboxPatch(
            (0.57, 0.44), 0.38, 0.16, boxstyle="round,pad=0.02",
            facecolor="#fee2e2", edgecolor="#ef4444", linewidth=2))
        ax.text(0.76, 0.52, f"Predicted\n{case['predicted']}",
                ha="center", va="center", fontsize=10, color="#991b1b", fontweight="bold")

        ax.annotate("", xy=(0.57, 0.52), xytext=(0.43, 0.52),
                    arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.5))

        ax.text(0.5, 0.28, case["note"], ha="center", va="top",
                fontsize=10, color="#475569", multialignment="center")

    plt.tight_layout()
    save(fig, "failure_analysis.png")


if __name__ == "__main__":
    print("Generating evaluation charts...")
    chart_classification()
    chart_safety()
    chart_routing()
    chart_retrieval()
    chart_failures()
    chart_summary()
    print(f"\nAll charts saved to: {OUT_DIR}")
