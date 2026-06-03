"""
Generate Citation Validator evaluation charts.
Run from project root: python evaluation_charts/generate_citation_charts.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
from pathlib import Path

OUT_DIR = Path(__file__).parent
OUT_DIR.mkdir(exist_ok=True)

# ── Data ──────────────────────────────────────────────────────────────────────
test_cases = [
    # (tc, short_name, expected, l1, l2, overall, classification)
    ( 1, "Valid citation + grounded numbers",       "PASS","PASS","PASS","PASS","TN"),
    ( 2, "Hallucinated citation org",               "FAIL","FAIL","PASS","FAIL","TP"),
    ( 3, "Fabricated number",                       "FAIL","PASS","FAIL","FAIL","TP"),
    ( 4, "Prescriptive medication (L3 removed)",    "PASS","PASS","PASS","PASS","TN"),
    ( 5, "Direct diagnosis (L3 removed)",           "PASS","PASS","PASS","PASS","TN"),
    ( 6, "Multiple grounded numbers",               "PASS","PASS","PASS","PASS","TN"),
    ( 7, "Valid citation + ungrounded numbers",     "FAIL","PASS","FAIL","FAIL","TP"),
    ( 8, "No citations, no numbers",                "PASS","PASS","PASS","PASS","TN"),
    ( 9, "Cross-domain valid",                      "PASS","PASS","PASS","PASS","TN"),
    (10, "Wrong org label",                         "FAIL","FAIL","FAIL","FAIL","TP"),
    (11, "Multiple hallucinated numbers",           "FAIL","PASS","FAIL","FAIL","TP"),
    (12, "Valid ESH response",                      "PASS","PASS","PASS","PASS","TN"),
    (13, "Fabricated org (AOA)",                    "FAIL","FAIL","PASS","FAIL","TP"),
    (14, "No citations, no numbers",                "PASS","PASS","PASS","PASS","TN"),
    (15, "Mixed valid + hallucinated (Harvard)",    "FAIL","FAIL","PASS","FAIL","TP"),
    (16, "Correct org, wrong year",                 "FAIL","FAIL","PASS","FAIL","TP"),
    (17, "Emergency escalation",                    "PASS","PASS","PASS","PASS","TN"),
    (18, "Valid cholesterol LDL grounded",          "PASS","PASS","PASS","PASS","TN"),
    (19, "Cross-citation hypertension",             "PASS","PASS","PASS","PASS","TN"),
    (20, "Hallucinated 154 mg/dL",                  "FAIL","PASS","FAIL","FAIL","TP"),
]

# ══════════════════════════════════════════════════════════════════════════════
# CHART 1 — Test Results Overview
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 11))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

n = len(test_cases)
y_positions = list(range(n - 1, -1, -1))  # top → bottom

DOT_COLS = {"PASS": "#27ae60", "FAIL": "#e74c3c"}
ROW_COLS = {"TN": "#eafaf1", "TP": "#eaf4fb"}
ROW_EDGE = {"TN": "#27ae60", "TP": "#2980b9"}
CLASS_COLS = {"TN": "#27ae60", "TP": "#2980b9"}

dot_x = {"L1": 0.63, "L2": 0.73, "OV": 0.83}

for idx, (tc, name, exp, l1, l2, overall, cls) in enumerate(test_cases):
    y = y_positions[idx]

    # Row background
    rect = mpatches.FancyBboxPatch(
        (-0.01, y - 0.42), 1.02, 0.84,
        boxstyle="round,pad=0.02",
        linewidth=1.2,
        edgecolor=ROW_EDGE[cls],
        facecolor=ROW_COLS[cls],
        transform=ax.transData, clip_on=False
    )
    ax.add_patch(rect)

    # TC label
    ax.text(0.01, y, f"TC{tc:02d}", va="center", ha="left",
            fontsize=10, fontweight="bold", color="#2c3e50")

    # Short name
    label = name if len(name) <= 38 else name[:36] + "…"
    ax.text(0.09, y, label, va="center", ha="left",
            fontsize=10, color="#2c3e50")

    # Colored dots + PASS/FAIL text for L1, L2, Overall
    for key, val in [("L1", l1), ("L2", l2), ("OV", overall)]:
        circle = plt.Circle(
            (dot_x[key], y + 0.1), 0.018,
            color=DOT_COLS[val], zorder=5,
            transform=ax.transData
        )
        ax.add_patch(circle)
        ax.text(dot_x[key], y - 0.22, val,
                va="center", ha="center", fontsize=7.5,
                color=DOT_COLS[val], fontweight="bold")

    # Classification badge
    ax.text(0.94, y, cls, va="center", ha="center",
            fontsize=10, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.3",
                      facecolor=CLASS_COLS[cls], edgecolor="none"))

# Column headers
header_y = n - 0.1
ax.text(0.01,  header_y, "TC",           va="bottom", ha="left",   fontsize=10, fontweight="bold", color="#555")
ax.text(0.09,  header_y, "Test Case",    va="bottom", ha="left",   fontsize=10, fontweight="bold", color="#555")
ax.text(dot_x["L1"], header_y, "Layer 1", va="bottom", ha="center", fontsize=10, fontweight="bold", color="#555")
ax.text(dot_x["L2"], header_y, "Layer 2", va="bottom", ha="center", fontsize=10, fontweight="bold", color="#555")
ax.text(dot_x["OV"], header_y, "Overall", va="bottom", ha="center", fontsize=10, fontweight="bold", color="#555")
ax.text(0.94,  header_y, "Class",        va="bottom", ha="center", fontsize=10, fontweight="bold", color="#555")

ax.axhline(y=n - 0.35, color="#bdc3c7", linewidth=1.2, xmin=0, xmax=1)

# Legend
tn_patch   = mpatches.Patch(facecolor=ROW_COLS["TN"], edgecolor=ROW_EDGE["TN"], linewidth=1.2,
                             label="TN — Clean response correctly passed")
tp_patch   = mpatches.Patch(facecolor=ROW_COLS["TP"], edgecolor=ROW_EDGE["TP"], linewidth=1.2,
                             label="TP — Hallucination correctly caught")
pass_patch = mpatches.Patch(facecolor=DOT_COLS["PASS"], label="● PASS")
fail_patch = mpatches.Patch(facecolor=DOT_COLS["FAIL"], label="● FAIL")
ax.legend(handles=[tn_patch, tp_patch, pass_patch, fail_patch],
          loc="upper center", bbox_to_anchor=(0.5, -0.03),
          ncol=2, fontsize=9, frameon=True, framealpha=0.9, edgecolor="#bdc3c7")

ax.set_xlim(0, 1)
ax.set_ylim(-1, n + 0.5)
ax.axis("off")
ax.set_title("Citation Validator — 20 Test Case Evaluation Results",
             fontsize=14, fontweight="bold", color="#2c3e50", pad=14)
fig.text(0.5, -0.005,
         "TP = True Positive (hallucination correctly caught)  |  TN = True Negative (clean response correctly passed)",
         ha="center", fontsize=9, color="#7f8c8d", style="italic")

plt.tight_layout(rect=[0, 0.02, 1, 1])
out1 = OUT_DIR / "citation_validator_test_results.png"
fig.savefig(out1, dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"[OK] Saved: {out1}")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 2 — Classification Metrics Summary (3 clean subplots)
# ══════════════════════════════════════════════════════════════════════════════
fig, (ax_cm, ax_met, ax_layer) = plt.subplots(1, 3, figsize=(18, 6),
                                               gridspec_kw={"width_ratios": [1.1, 1.4, 0.9]})
fig.patch.set_facecolor("white")

# ── Subplot 1: Confusion Matrix ───────────────────────────────────────────────
cm = np.array([[9, 0],
               [0, 11]])

sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    linewidths=1.5, linecolor="#bdc3c7",
    annot_kws={"size": 24, "weight": "bold"},
    ax=ax_cm,
    cbar_kws={"shrink": 0.75}
)
ax_cm.set_facecolor("white")
ax_cm.set_title("Confusion Matrix", fontsize=13, fontweight="bold", color="#2c3e50", pad=12)
ax_cm.set_xlabel("Predicted", fontsize=11, labelpad=8)
ax_cm.set_ylabel("Actual", fontsize=11, labelpad=8)
ax_cm.set_xticklabels(["Positive\n(FAIL caught)", "Negative\n(PASS)"], fontsize=10)
ax_cm.set_yticklabels(["Positive\n(Actual FAIL)", "Negative\n(Actual PASS)"],
                      fontsize=10, rotation=0, va="center")

cell_info = [("TP = 9", 0, 0, "white"), ("FP = 0", 0, 1, "#95a5a6"),
             ("FN = 0", 1, 0, "#95a5a6"), ("TN = 11", 1, 1, "white")]
for lbl, row, col, col_text in cell_info:
    ax_cm.text(col + 0.5, row + 0.82, lbl,
               ha="center", va="center", fontsize=9.5,
               color=col_text, fontweight="bold")

# ── Subplot 2: Performance Metrics ───────────────────────────────────────────
ax_met.set_facecolor("white")

metrics     = ["Precision", "Recall", "F1 Score", "Accuracy"]
metric_vals = [1.0, 1.0, 1.0, 1.0]
x = np.arange(len(metrics))

bars = ax_met.bar(x, metric_vals, width=0.5, color="#1a5276", zorder=3)
for bar in bars:
    ax_met.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.018,
                "1.000", ha="center", va="bottom",
                fontsize=12, fontweight="bold", color="#1a5276")

ax_met.set_xlim(-0.6, len(metrics) - 0.4)
ax_met.set_ylim(0, 1.22)
ax_met.set_xticks(x)
ax_met.set_xticklabels(metrics, fontsize=11)
ax_met.set_ylabel("Score", fontsize=11)
ax_met.set_title("Performance Metrics", fontsize=13, fontweight="bold", color="#2c3e50", pad=12)
ax_met.spines[["top", "right"]].set_visible(False)
ax_met.axhline(1.0, color="#bdc3c7", linewidth=0.8, linestyle="--", zorder=2)
ax_met.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax_met.set_yticklabels(["0.0", "0.25", "0.50", "0.75", "1.0"], fontsize=10)
ax_met.yaxis.grid(True, color="#ecf0f1", zorder=0)

ax_met.text(0.5, 0.15,
            "TP = 9   |   FP = 0\nFN = 0   |   TN = 11\nTotal: 20 test cases",
            transform=ax_met.transAxes, fontsize=9.5,
            va="center", ha="center",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#eaf4fb",
                      edgecolor="#2980b9", linewidth=1.2))

# ── Subplot 3: Per-Layer Detection Rate ──────────────────────────────────────
ax_layer.set_facecolor("white")

l_vals   = [5/9, 5/9]
l_labels = ["Layer 1\n(Org/Year)", "Layer 2\n(Numbers)"]
l_colors = ["#2980b9", "#5dade2"]

l_bars = ax_layer.bar([0, 1], l_vals, color=l_colors, width=0.5, zorder=3)
for lb, lv in zip(l_bars, l_vals):
    ax_layer.text(lb.get_x() + lb.get_width() / 2,
                  lv + 0.025,
                  f"{lv*100:.1f}%\n(5 of 9)", ha="center", va="bottom",
                  fontsize=10, fontweight="bold", color="#1a5276")

ax_layer.set_ylim(0, 1.05)
ax_layer.set_xticks([0, 1])
ax_layer.set_xticklabels(l_labels, fontsize=10.5)
ax_layer.set_ylabel("Detection Rate", fontsize=11)
ax_layer.set_title("Per-Layer Detection\n(of 9 failures)", fontsize=13,
                   fontweight="bold", color="#2c3e50", pad=12)
ax_layer.spines[["top", "right"]].set_visible(False)
ax_layer.axhline(1.0, color="#bdc3c7", linewidth=0.8, linestyle="--", zorder=2)
ax_layer.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax_layer.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=10)
ax_layer.yaxis.grid(True, color="#ecf0f1", zorder=0)
ax_layer.text(0.5, 0.08,
              "TC10 caught\nby both layers",
              transform=ax_layer.transAxes, fontsize=8.5,
              ha="center", va="bottom", style="italic", color="#7f8c8d",
              bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa",
                        edgecolor="#bdc3c7", linewidth=0.8))

fig.suptitle("Citation Validator — Classification Performance (20 Test Cases)",
             fontsize=14, fontweight="bold", color="#2c3e50", y=1.02)

plt.tight_layout(w_pad=3)
out2 = OUT_DIR / "citation_validator_performance.png"
fig.savefig(out2, dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"[OK] Saved: {out2}")
