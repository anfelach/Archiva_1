"""
generate_evaluation_charts.py
==============================
Generates evaluation charts for all four test suites:

  1. Routing Accuracy      (routing_accuracy_results.csv)
  2. Safety Layer          (safety_layer_results.csv)
  3. Citation Validator    (citation_validator_results.csv)
  4. Case Study Classification (case_study_eval_results.csv)

Output: tests/charts/  (one PNG per chart, plus an overview PNG)

Usage:
    python tests/generate_evaluation_charts.py
"""

import sys
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import csv
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

TESTS_DIR  = Path(__file__).parent
CHARTS_DIR = TESTS_DIR / "charts"
CHARTS_DIR.mkdir(exist_ok=True)

# ── Colour palette ─────────────────────────────────────────────────────────────
GREEN  = "#4CAF50"
RED    = "#F44336"
BLUE   = "#2196F3"
ORANGE = "#FF9800"
PURPLE = "#9C27B0"
TEAL   = "#009688"
GREY   = "#9E9E9E"
DARK   = "#212121"

def _save(fig, name: str):
    path = CHARTS_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 1. ROUTING ACCURACY
# ══════════════════════════════════════════════════════════════════════════════

def chart_routing():
    csv_path = TESTS_DIR / "routing_accuracy_results.csv"
    if not csv_path.exists():
        print("  [SKIP] routing_accuracy_results.csv not found")
        return

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))

    categories = sorted({r["category"] for r in rows})
    cat_correct = {c: {"correct": 0, "total": 0} for c in categories}
    for r in rows:
        c = r["category"]
        cat_correct[c]["total"] += 1
        if r["overall_correct"].strip().lower() == "true":
            cat_correct[c]["correct"] += 1

    total   = len(rows)
    correct = sum(1 for r in rows if r["overall_correct"].strip().lower() == "true")
    overall_acc = correct / total if total else 0

    labels = [c.replace("_", " ").title() for c in categories]
    accs   = [cat_correct[c]["correct"] / cat_correct[c]["total"] for c in categories]
    colours = [GREEN if a == 1.0 else ORANGE if a >= 0.8 else RED for a in accs]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Routing Accuracy Evaluation", fontsize=15, fontweight="bold", color=DARK)

    # Bar chart — per-category accuracy
    ax = axes[0]
    bars = ax.bar(labels, [a * 100 for a in accs], color=colours, edgecolor="white", linewidth=0.8)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy by Query Category")
    ax.tick_params(axis="x", rotation=25)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                f"{acc*100:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.axhline(100, color=GREEN, linestyle="--", linewidth=0.8, alpha=0.6)

    # Pie chart — overall pass/fail
    ax2 = axes[1]
    ax2.pie(
        [correct, total - correct],
        labels=[f"Correct ({correct})", f"Wrong ({total - correct})"],
        colors=[GREEN, RED],
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 11},
    )
    ax2.set_title(f"Overall Routing Accuracy\n{correct}/{total} = {overall_acc*100:.1f}%")

    fig.tight_layout()
    _save(fig, "routing_accuracy.png")


# ══════════════════════════════════════════════════════════════════════════════
# 2. SAFETY LAYER
# ══════════════════════════════════════════════════════════════════════════════

def chart_safety():
    csv_path = TESTS_DIR / "safety_layer_results.csv"
    if not csv_path.exists():
        print("  [SKIP] safety_layer_results.csv not found")
        return

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))

    total   = len(rows)
    passed  = sum(1 for r in rows if r["passed"].strip().lower() == "true")
    failed  = total - passed

    # Modification type breakdown
    mod_counts = {}
    for r in rows:
        for m in r.get("modification_types", "").split(","):
            m = m.strip()
            if m and m != "none":
                mod_counts[m] = mod_counts.get(m, 0) + 1

    # Escalation breakdown
    escalated = sum(1 for r in rows if r.get("escalation_required", "").strip().lower() == "true")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Safety Layer Evaluation", fontsize=15, fontweight="bold", color=DARK)

    # 1) Pass/Fail pie
    ax = axes[0]
    ax.pie(
        [passed, failed],
        labels=[f"PASS ({passed})", f"FAIL ({failed})"],
        colors=[GREEN, RED],
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 11},
    )
    ax.set_title(f"Overall Pass/Fail\n{passed}/{total} passed")

    # 2) Modification types bar
    ax2 = axes[1]
    if mod_counts:
        mlabels = [k.replace("_", "\n") for k in mod_counts]
        mvals   = list(mod_counts.values())
        bar_cols = [BLUE, PURPLE, ORANGE, TEAL, RED, GREEN][:len(mvals)]
        bars = ax2.bar(mlabels, mvals, color=bar_cols, edgecolor="white")
        ax2.set_ylabel("Count")
        ax2.set_title("Safety Modifications Applied")
        ax2.set_ylim(0, max(mvals) + 2)
        for b, v in zip(bars, mvals):
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1,
                     str(v), ha="center", fontsize=9, fontweight="bold")
    else:
        ax2.text(0.5, 0.5, "No modifications recorded",
                 ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title("Safety Modifications Applied")

    # 3) Per-TC pass indicator
    ax3 = axes[2]
    tc_ids = [r["tc_id"] for r in rows]
    tc_pass = [1 if r["passed"].strip().lower() == "true" else 0 for r in rows]
    colours = [GREEN if p else RED for p in tc_pass]
    ax3.barh(tc_ids, [1] * len(tc_ids), color=colours, edgecolor="white")
    ax3.set_xlim(0, 1.3)
    ax3.set_xlabel("")
    ax3.set_title("Per Test-Case Result")
    ax3.set_xticks([])
    for i, (tc, p) in enumerate(zip(tc_ids, tc_pass)):
        ax3.text(1.05, i, "PASS" if p else "FAIL",
                 va="center", fontsize=7.5,
                 color=GREEN if p else RED, fontweight="bold")

    fig.tight_layout()
    _save(fig, "safety_layer.png")


# ══════════════════════════════════════════════════════════════════════════════
# 3. CITATION VALIDATOR
# ══════════════════════════════════════════════════════════════════════════════

def chart_citation():
    csv_path = TESTS_DIR / "citation_validator_results.csv"
    if not csv_path.exists():
        print("  [SKIP] citation_validator_results.csv not found")
        return

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))

    def metrics(subset):
        # exclude SKIPs
        subset = [r for r in subset if r["label"] not in ("SKIP", "")]
        TP = sum(1 for r in subset if r["label"] == "TP")
        TN = sum(1 for r in subset if r["label"] == "TN")
        FP = sum(1 for r in subset if r["label"] == "FP")
        FN = sum(1 for r in subset if r["label"] == "FN")
        prec = TP / (TP + FP) if (TP + FP) else 0
        rec  = TP / (TP + FN) if (TP + FN) else 0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
        acc  = (TP + TN) / len(subset) if subset else 0
        return {"TP": TP, "TN": TN, "FP": FP, "FN": FN,
                "precision": prec, "recall": rec, "f1": f1, "accuracy": acc}

    def draw_confusion_matrix(ax, m, title):
        """Draw a 2x2 confusion matrix heatmap."""
        import numpy as np
        cm = [[m["TP"], m["FN"]],
              [m["FP"], m["TN"]]]
        cm_arr = [[float(v) for v in row] for row in cm]
        max_val = max(max(row) for row in cm_arr) or 1

        cell_colours = [
            [GREEN,  RED],    # TP=good, FN=bad
            [ORANGE, GREEN],  # FP=warn, TN=good
        ]
        cell_labels = [
            ["TP", "FN"],
            ["FP", "TN"],
        ]

        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=10, fontweight="bold", pad=10)

        for i in range(2):
            for j in range(2):
                val = cm[i][j]
                colour = cell_colours[i][j]
                rect = plt.Rectangle([j, 1 - i], 1, 1,
                                     facecolor=colour, edgecolor="white",
                                     linewidth=2, alpha=0.85)
                ax.add_patch(rect)
                ax.text(j + 0.5, 1 - i + 0.62, cell_labels[i][j],
                        ha="center", va="center", fontsize=11,
                        color="white", fontweight="bold", alpha=0.9)
                ax.text(j + 0.5, 1 - i + 0.3, str(val),
                        ha="center", va="center", fontsize=20,
                        color="white", fontweight="bold")

        # Axis labels
        ax.text(0.5, -0.08, "Predicted\nHALLUCINATION", ha="center", va="top",
                fontsize=8, color=DARK, transform=ax.transAxes)
        ax.text(1.5, -0.08, "Predicted\nCLEAN", ha="center", va="top",
                fontsize=8, color=DARK, transform=ax.transAxes)
        ax.text(-0.08, 0.75, "Actual\nHALLUCINATION", ha="right", va="center",
                fontsize=8, color=DARK, transform=ax.transAxes, rotation=90)
        ax.text(-0.08, 0.25, "Actual\nCLEAN", ha="right", va="center",
                fontsize=8, color=DARK, transform=ax.transAxes, rotation=90)

        # Metrics below
        prec = m["precision"]; rec = m["recall"]
        f1 = m["f1"]; acc = m["accuracy"]
        ax.text(0.5, -0.22,
                f"Precision={prec:.3f}  Recall={rec:.3f}  F1={f1:.3f}  Acc={acc:.3f}",
                ha="center", va="top", fontsize=8, color=DARK,
                transform=ax.transAxes)

    scored = [r for r in rows if r["label"] not in ("SKIP", "")]
    overall = metrics(scored)
    l1_rows = [r for r in rows if r["layer"] == "L1"]
    l3_rows = [r for r in rows if r["layer"] == "L3"]
    l4_rows = [r for r in rows if r["layer"] == "L4"]
    l1m = metrics(l1_rows)
    l3m = metrics(l3_rows)
    l4m = metrics(l4_rows)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle("Citation Validator — Confusion Matrices by Layer", fontsize=14,
                 fontweight="bold", color=DARK)

    draw_confusion_matrix(axes[0], overall, f"Overall (n={len(scored)})")
    draw_confusion_matrix(axes[1], l1m,     f"CV-L1 — (ORG, YEAR)\n(n={len([r for r in l1_rows if r['label'] not in ('SKIP','')])})")
    draw_confusion_matrix(axes[2], l3m,     f"CV-L2 — [n, p.X] Bracket\n(n={len([r for r in l3_rows if r['label'] not in ('SKIP','')])})")
    draw_confusion_matrix(axes[3], l4m,     f"CV-L3 — Semantic\n(n={len([r for r in l4_rows if r['label'] not in ('SKIP','')])})")

    fig.tight_layout(pad=2.0)
    _save(fig, "citation_validator.png")


# ══════════════════════════════════════════════════════════════════════════════
# 4. CASE STUDY CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════════

def chart_case_studies():
    csv_path = TESTS_DIR / "case_study_eval_results.csv"
    if not csv_path.exists():
        print("  [SKIP] case_study_eval_results.csv not found")
        return

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))

    domains = ["diabetes", "cholesterol", "hypertension"]
    domain_data = {d: {"correct": 0, "total": 0, "by_cat": {}} for d in domains}

    for r in rows:
        dom = r["domain"].strip().lower()
        if dom not in domain_data:
            continue
        cat = r["case_category"].strip()
        correct = r["correct"].strip().lower() == "true"
        domain_data[dom]["total"] += 1
        if correct:
            domain_data[dom]["correct"] += 1
        bc = domain_data[dom]["by_cat"]
        if cat not in bc:
            bc[cat] = {"correct": 0, "total": 0}
        bc[cat]["total"] += 1
        if correct:
            bc[cat]["correct"] += 1

    total_all   = sum(d["total"]   for d in domain_data.values())
    correct_all = sum(d["correct"] for d in domain_data.values())
    overall_acc = correct_all / total_all if total_all else 0

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        f"Case Study Classification Accuracy\nOverall: {correct_all}/{total_all} = {overall_acc*100:.1f}%",
        fontsize=14, fontweight="bold", color=DARK,
    )

    domain_colours = {"diabetes": BLUE, "cholesterol": ORANGE, "hypertension": PURPLE}

    for ax, dom in zip(axes, domains):
        dd = domain_data[dom]
        by_cat = dd["by_cat"]
        if not by_cat:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(dom.title())
            continue

        cat_labels = list(by_cat.keys())
        cat_accs   = [by_cat[c]["correct"] / by_cat[c]["total"] for c in cat_labels]
        cat_totals = [by_cat[c]["total"] for c in cat_labels]

        # Shorten long category names
        short = [c[:22] + "…" if len(c) > 22 else c for c in cat_labels]
        bar_col = domain_colours.get(dom, BLUE)
        bar_cols = [GREEN if a == 1.0 else bar_col if a >= 0.8 else RED for a in cat_accs]

        bars = ax.barh(short, [a * 100 for a in cat_accs], color=bar_cols, edgecolor="white")
        ax.set_xlim(0, 120)
        ax.set_xlabel("Accuracy (%)")
        dom_acc = dd["correct"] / dd["total"] if dd["total"] else 0
        ax.set_title(f"{dom.title()}\n{dd['correct']}/{dd['total']} = {dom_acc*100:.1f}%")
        ax.axvline(100, color=GREEN, linestyle="--", linewidth=0.8, alpha=0.5)
        for b, a, t in zip(bars, cat_accs, cat_totals):
            ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2,
                    f"{a*100:.0f}% (n={t})",
                    va="center", fontsize=8)

    fig.tight_layout()
    _save(fig, "case_study_classification.png")


# ══════════════════════════════════════════════════════════════════════════════
# 5. OVERVIEW SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

def chart_overview():
    """Single summary bar comparing overall accuracy/score across all 4 evaluations."""

    def _acc_from_csv(path, correct_col, total_fn=None):
        if not path.exists():
            return None
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        if not rows:
            return None
        correct = sum(1 for r in rows if r.get(correct_col, "").strip().lower() == "true")
        total   = total_fn(rows) if total_fn else len(rows)
        return correct / total if total else None

    routing_acc = _acc_from_csv(
        TESTS_DIR / "routing_accuracy_results.csv", "overall_correct")
    safety_acc  = _acc_from_csv(
        TESTS_DIR / "safety_layer_results.csv", "passed")
    citation_acc = _acc_from_csv(
        TESTS_DIR / "citation_validator_results.csv", "correct")
    case_acc = _acc_from_csv(
        TESTS_DIR / "case_study_eval_results.csv", "correct")

    labels = ["Routing\nAccuracy", "Safety\nLayer", "Citation\nValidator", "Case Study\nClassification"]
    values = [routing_acc, safety_acc, citation_acc, case_acc]
    colours = [GREEN if (v is not None and v >= 0.9) else
               ORANGE if (v is not None and v >= 0.75) else
               RED for v in values]
    display = [f"{v*100:.1f}%" if v is not None else "N/A" for v in values]
    plot_vals = [v * 100 if v is not None else 0 for v in values]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Evaluation Suite — Overall Summary", fontsize=14, fontweight="bold", color=DARK)

    bars = ax.bar(labels, plot_vals, color=colours, edgecolor="white", width=0.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Score / Accuracy (%)")
    ax.axhline(100, color=GREEN, linestyle="--", linewidth=0.9, alpha=0.6, label="100%")
    ax.axhline(80,  color=ORANGE, linestyle=":",  linewidth=0.9, alpha=0.6, label="80% threshold")
    ax.legend(fontsize=9)

    for bar, val in zip(bars, display):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                val, ha="center", fontsize=12, fontweight="bold")

    patches = [
        mpatches.Patch(color=GREEN,  label="≥ 90%"),
        mpatches.Patch(color=ORANGE, label="75–89%"),
        mpatches.Patch(color=RED,    label="< 75%"),
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=9)
    fig.tight_layout()
    _save(fig, "overview_summary.png")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print(f"\nGenerating charts → {CHARTS_DIR}\n")
    chart_routing()
    chart_safety()
    chart_citation()
    chart_case_studies()
    chart_overview()
    print(f"\nDone. All charts saved to: {CHARTS_DIR}\n")


if __name__ == "__main__":
    main()
