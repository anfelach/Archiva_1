# tests/plot_eval_results.py
"""
Generates a bar chart from eval_results.json for the progress report.
Run from the project root:
    python tests/plot_eval_results.py
Output: tests/eval_chart.png
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Load results
results_path = Path(__file__).parent / "eval_results.json"
with open(results_path, "r", encoding="utf-8") as f:
    data = json.load(f)

domains = ["Diabetes", "Hypertension", "Cholesterol", "Overall"]
by_domain = data["by_domain"]
overall = data["overall"]

recall1  = [by_domain["diabetes"]["recall_at_1"]    * 100,
            by_domain["hypertension"]["recall_at_1"] * 100,
            by_domain["cholesterol"]["recall_at_1"]  * 100,
            overall["recall_at_1"]                   * 100]

recall3  = [by_domain["diabetes"]["recall_at_3"]    * 100,
            by_domain["hypertension"]["recall_at_3"] * 100,
            by_domain["cholesterol"]["recall_at_3"]  * 100,
            overall["recall_at_3"]                   * 100]

hit_rate = [by_domain["diabetes"]["hit_rate"]    * 100,
            by_domain["hypertension"]["hit_rate"] * 100,
            by_domain["cholesterol"]["hit_rate"]  * 100,
            overall["hit_rate"]                   * 100]

mrr      = [by_domain["diabetes"]["mrr"],
            by_domain["hypertension"]["mrr"],
            by_domain["cholesterol"]["mrr"],
            overall["mrr"]]

# ── Plot ──────────────────────────────────────────────────────────────────────
x = np.arange(len(domains))
width = 0.2

fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor("#f8f9fa")
ax.set_facecolor("#f8f9fa")

bars1 = ax.bar(x - 1.5*width, recall1,  width, label="Recall@1",  color="#4C72B0", zorder=3)
bars2 = ax.bar(x - 0.5*width, recall3,  width, label="Recall@3",  color="#55A868", zorder=3)
bars3 = ax.bar(x + 0.5*width, hit_rate, width, label="Hit Rate",  color="#C44E52", zorder=3)
bars4 = ax.bar(x + 1.5*width, [m*100 for m in mrr], width, label="MRR (×100)", color="#DD8452", zorder=3)

# Value labels on bars
for bars in [bars1, bars2, bars3, bars4]:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")

ax.set_xlabel("Domain", fontsize=12, labelpad=8)
ax.set_ylabel("Score (%)", fontsize=12, labelpad=8)
ax.set_title(
    "SynergisticAI — Retrieval Evaluation Results\n"
    "24 Ground-Truth Questions (8 per Domain) · Azure text-embedding-3-large",
    fontsize=13, fontweight="bold", pad=12
)
ax.set_xticks(x)
ax.set_xticklabels(domains, fontsize=11)
ax.set_ylim(0, 108)
ax.yaxis.grid(True, linestyle="--", alpha=0.6, zorder=0)
ax.legend(fontsize=10, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
out_path = Path(__file__).parent / "eval_chart.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Chart saved to: {out_path}")
plt.show()
