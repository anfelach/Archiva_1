"""
Report generation: reads CSV results and produces markdown summary reports.
"""
import csv
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Optional

from evaluation.config import RESULTS_DIR
from evaluation.helpers import safe_mean


def _read_csv(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _parse_float(val):
    if val in (None, "", "N/A"):
        return None
    try:
        v = float(val)
        return v if v == v else None
    except (ValueError, TypeError):
        return None


def _stats(values):
    clean = [v for v in values if v is not None]
    if not clean:
        return {"mean": None, "median": None, "min": None, "max": None, "count": 0}
    clean.sort()
    n = len(clean)
    median = clean[n // 2] if n % 2 else (clean[n // 2 - 1] + clean[n // 2]) / 2
    return {
        "mean": sum(clean) / n,
        "median": median,
        "min": min(clean),
        "max": max(clean),
        "count": n,
    }


def _fmt(val, decimals=4):
    if val is None:
        return "—"
    return f"{val:.{decimals}f}"


def _has_deepeval_data(rows: List[Dict]) -> bool:
    return any(
        _parse_float(r.get("de_faithfulness")) is not None
        or _parse_float(r.get("de_answer_relevancy")) is not None
        or _parse_float(r.get("de_ctx_precision")) is not None
        or _parse_float(r.get("de_ctx_recall")) is not None
        or _parse_float(r.get("de_hallucination")) is not None
        for r in rows
    )


def generate_per_domain_report(rows: List[Dict], metric_keys: List[str]) -> str:
    by_domain = defaultdict(list)
    for r in rows:
        by_domain[r.get("domain", "unknown")].append(r)

    lines = []
    lines.append("| Domain | " + " | ".join(k.replace("_", " ").title() for k in metric_keys) + " | Count |")
    lines.append("|--------|" + "|".join(["-------"] * len(metric_keys)) + "|-------|")

    for domain in sorted(by_domain):
        domain_rows = by_domain[domain]
        cells = []
        for mk in metric_keys:
            vals = [_parse_float(r.get(mk)) for r in domain_rows]
            s = _stats(vals)
            cells.append(_fmt(s["mean"]))
        lines.append(f"| {domain.capitalize()} | " + " | ".join(cells) + f" | {len(domain_rows)} |")

    all_cells = []
    for mk in metric_keys:
        vals = [_parse_float(r.get(mk)) for r in rows]
        s = _stats(vals)
        all_cells.append(_fmt(s["mean"]))
    lines.append(f"| **Overall** | " + " | ".join(f"**{c}**" for c in all_cells) + f" | **{len(rows)}** |")

    return "\n".join(lines)


def generate_pipeline_metrics_report(rows: List[Dict]) -> str:
    total = len(rows)
    if total == 0:
        return "No pipeline results available."

    routing_correct = sum(1 for r in rows if r.get("routing_correct") in (True, "True"))
    has_citations = sum(1 for r in rows if r.get("has_citations") in (True, "True"))
    safety_modified = sum(1 for r in rows if r.get("safety_modified") in (True, "True"))
    escalation = sum(1 for r in rows if r.get("escalation_triggered") in (True, "True"))

    latencies = [_parse_float(r.get("latency_seconds")) for r in rows]
    lat_stats = _stats(latencies)

    lines = [
        f"- **Routing Accuracy**: {routing_correct}/{total} ({100*routing_correct/total:.1f}%)",
        f"- **Citation Presence**: {has_citations}/{total} ({100*has_citations/total:.1f}%)",
        f"- **Safety Modifications**: {safety_modified}/{total} ({100*safety_modified/total:.1f}%)",
        f"- **Escalations Triggered**: {escalation}/{total}",
        f"- **Latency**: mean={_fmt(lat_stats['mean'], 1)}s, "
        f"median={_fmt(lat_stats['median'], 1)}s, "
        f"min={_fmt(lat_stats['min'], 1)}s, max={_fmt(lat_stats['max'], 1)}s",
    ]
    return "\n".join(lines)


def generate_framework_comparison(rows: List[Dict]) -> str:
    pairs = [
        ("Faithfulness", "faithfulness", "de_faithfulness"),
        ("Answer Relevancy", "answer_relevancy", "de_answer_relevancy"),
        ("Context Precision", "context_precision", "de_ctx_precision"),
        ("Context Recall", "context_recall", "de_ctx_recall"),
        ("Hallucination", None, "de_hallucination"),
    ]

    lines = []
    lines.append("| Metric | RAGAS | DeepEval | Delta |")
    lines.append("|--------|-------|----------|-------|")

    for label, ragas_key, de_key in pairs:
        ragas_mean = None
        if ragas_key:
            ragas_vals = [_parse_float(r.get(ragas_key)) for r in rows]
            ragas_mean = _stats(ragas_vals)["mean"]

        de_vals = [_parse_float(r.get(de_key)) for r in rows]
        de_mean = _stats(de_vals)["mean"]

        if ragas_mean is not None and de_mean is not None:
            delta = f"{de_mean - ragas_mean:+.4f}"
        else:
            delta = "—"

        lines.append(f"| {label} | {_fmt(ragas_mean)} | {_fmt(de_mean)} | {delta} |")

    return "\n".join(lines)


def generate_deepeval_reasons(rows: List[Dict], metric_key: str, reason_key: str, label: str, n=3) -> str:
    scored = []
    for r in rows:
        score = _parse_float(r.get(metric_key))
        reason = r.get(reason_key, "")
        if score is not None and reason and not reason.startswith("ERROR"):
            scored.append((score, r.get("question", ""), reason))

    if not scored:
        return ""

    scored.sort(key=lambda x: x[0])
    lines = [f"**{label}** (lowest {n} scores):"]
    for score, question, reason in scored[:n]:
        q_short = question[:80] + "..." if len(question) > 80 else question
        reason_short = reason[:300] + "..." if len(reason) > 300 else reason
        lines.append(f"- **{score:.2f}** — *{q_short}*")
        lines.append(f"  > {reason_short}")

    return "\n".join(lines)


def generate_summary_markdown(results_dir: Optional[Path] = None) -> str:
    results_dir = results_dir or RESULTS_DIR
    report_lines = []
    report_lines.append("# RAG Evaluation Summary Report")
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")

    # Stage 1 — Retrieval
    stage1_files = sorted(results_dir.glob("retrieval_*.csv"))
    if stage1_files:
        report_lines.append("## 1. Retrieval Quality (Stage 1)")
        report_lines.append("Metrics: Context Precision, Context Recall\n")
        for f in stage1_files:
            rows = _read_csv(f)
            if not rows:
                continue
            report_lines.append(f"### {f.stem}")
            report_lines.append("#### RAGAS Scores")
            report_lines.append(generate_per_domain_report(rows, ["context_precision", "context_recall"]))
            report_lines.append("")
            if _has_deepeval_data(rows):
                report_lines.append("#### DeepEval Scores")
                report_lines.append(generate_per_domain_report(rows, ["de_ctx_precision", "de_ctx_recall"]))
                report_lines.append("")
    else:
        report_lines.append("## 1. Retrieval Quality (Stage 1)\nNo results found.\n")

    # Stage 2 — Component
    stage2_files = sorted(results_dir.glob("component_*.csv"))
    if stage2_files:
        report_lines.append("## 2. Component Response Quality (Stage 2)")
        report_lines.append("Metrics: Faithfulness, Answer Relevancy\n")
        for f in stage2_files:
            rows = _read_csv(f)
            if not rows:
                continue
            report_lines.append(f"### {f.stem}")
            report_lines.append("#### RAGAS Scores")
            report_lines.append(generate_per_domain_report(rows, ["faithfulness", "answer_relevancy"]))
            report_lines.append("")
            if _has_deepeval_data(rows):
                report_lines.append("#### DeepEval Scores")
                report_lines.append(generate_per_domain_report(rows, ["de_faithfulness", "de_answer_relevancy", "de_hallucination"]))
                report_lines.append("")
    else:
        report_lines.append("## 2. Component Response Quality (Stage 2)\nNo results found.\n")

    # Stage 3 — Pipeline
    stage3_files = sorted(results_dir.glob("pipeline_*.csv"))
    if stage3_files:
        report_lines.append("## 3. Full Pipeline Quality (Stage 3)")
        report_lines.append("Metrics: Faithfulness, Answer Relevancy + Pipeline Metrics\n")
        for f in stage3_files:
            rows = _read_csv(f)
            if not rows:
                continue
            report_lines.append(f"### {f.stem}")
            report_lines.append("#### RAGAS Scores")
            report_lines.append(generate_per_domain_report(rows, ["faithfulness", "answer_relevancy"]))
            report_lines.append("")

            if _has_deepeval_data(rows):
                report_lines.append("#### DeepEval Scores")
                report_lines.append(generate_per_domain_report(rows, ["de_faithfulness", "de_answer_relevancy", "de_hallucination"]))
                report_lines.append("")

            report_lines.append("#### Pipeline Metrics")
            report_lines.append(generate_pipeline_metrics_report(rows))
            report_lines.append("")

            # Category breakdown
            cats = set(r.get("category", "") for r in rows if r.get("category"))
            if len(cats) > 1:
                report_lines.append("#### By Category")
                for cat in sorted(cats):
                    cat_rows = [r for r in rows if r.get("category") == cat]
                    fa_vals = [_parse_float(r.get("faithfulness")) for r in cat_rows]
                    ar_vals = [_parse_float(r.get("answer_relevancy")) for r in cat_rows]
                    report_lines.append(
                        f"- **{cat}** ({len(cat_rows)} Q): "
                        f"Faithfulness={_fmt(_stats(fa_vals)['mean'])}, "
                        f"Relevancy={_fmt(_stats(ar_vals)['mean'])}"
                    )
                report_lines.append("")
    else:
        report_lines.append("## 3. Full Pipeline Quality (Stage 3)\nNo results found.\n")

    # Stage 2 vs 3 comparison
    if stage2_files and stage3_files:
        report_lines.append("## 4. Pipeline vs Component Comparison")
        s2_rows = _read_csv(stage2_files[0])
        s3_rows = _read_csv(stage3_files[0])
        s2_fa = _stats([_parse_float(r.get("faithfulness")) for r in s2_rows])
        s3_fa = _stats([_parse_float(r.get("faithfulness")) for r in s3_rows])
        s2_ar = _stats([_parse_float(r.get("answer_relevancy")) for r in s2_rows])
        s3_ar = _stats([_parse_float(r.get("answer_relevancy")) for r in s3_rows])

        report_lines.append("| Metric | Component (Stage 2) | Pipeline (Stage 3) | Delta |")
        report_lines.append("|--------|--------------------|--------------------|-------|")
        for name, s2, s3 in [("Faithfulness", s2_fa, s3_fa), ("Answer Relevancy", s2_ar, s3_ar)]:
            s2m = s2["mean"]
            s3m = s3["mean"]
            delta = f"{s3m - s2m:+.4f}" if s2m is not None and s3m is not None else "—"
            report_lines.append(f"| {name} | {_fmt(s2m)} | {_fmt(s3m)} | {delta} |")
        report_lines.append("\nPositive delta = pipeline improves over raw component output.")
        report_lines.append("")

    # Framework comparison (RAGAS vs DeepEval)
    all_rows = []
    for pattern in ["retrieval_*.csv", "component_*.csv", "pipeline_*.csv"]:
        for f in sorted(results_dir.glob(pattern)):
            all_rows.extend(_read_csv(f))

    if all_rows and _has_deepeval_data(all_rows):
        report_lines.append("## 5. Framework Comparison: RAGAS vs DeepEval")
        report_lines.append("Side-by-side mean scores across all evaluated questions.\n")
        report_lines.append(generate_framework_comparison(all_rows))
        report_lines.append("")
        report_lines.append("Positive delta = DeepEval scored higher than RAGAS.")
        report_lines.append("")

        # DeepEval reason explanations
        report_lines.append("## 6. DeepEval Score Explanations")
        report_lines.append("Showing reasoning for the lowest-scoring questions (DeepEval's unique feature).\n")

        for metric_key, reason_key, label in [
            ("de_faithfulness", "de_faithfulness_reason", "Faithfulness"),
            ("de_answer_relevancy", "de_answer_relevancy_reason", "Answer Relevancy"),
            ("de_hallucination", "de_hallucination_reason", "Hallucination"),
        ]:
            section = generate_deepeval_reasons(all_rows, metric_key, reason_key, label)
            if section:
                report_lines.append(section)
                report_lines.append("")

    return "\n".join(report_lines)


def write_report(results_dir: Optional[Path] = None):
    results_dir = results_dir or RESULTS_DIR
    content = generate_summary_markdown(results_dir)
    out = results_dir / "evaluation_report.md"
    out.write_text(content, encoding="utf-8")
    print(f"\n  Report written to {out}")
    return out
