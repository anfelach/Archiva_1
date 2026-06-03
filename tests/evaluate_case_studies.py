"""
Case Study Classification Evaluation
=====================================
Tests classification accuracy using real case study data from
data/processed/{domain}_cases/case_metadata.json

Samples cases from each category and verifies the domain agents classify
them correctly using the same deterministic threshold rules embedded in
the agent instructions (ADA, ACC/AHA guidelines).

Usage:
    python tests/evaluate_case_studies.py

Output:
    - Console summary: accuracy per category and domain
    - CSV saved to tests/case_study_eval_results.csv
"""

import asyncio
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from agents import Runner
from dotenv import load_dotenv

load_dotenv()

from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.diabetes import diabetes_agent
from src.agents_sdk.agents.hypertension_agent import hypertension_agent
from src.agents_sdk.agents.cholesterol_agent import cholesterol_agent

bootstrap_agents_sdk()

RANDOM_SEED = 42
SAMPLES_PER_CATEGORY = 5  # cases sampled per category per domain
CALL_DELAY_SECONDS = 1.2   # delay between API calls to avoid Azure rate limiting

DATA_ROOT = project_root / "data" / "processed"


# ─────────────────────────── THRESHOLD HELPERS ──────────────────────────────
# These mirror the rules inlined in each agent's instructions so the expected
# category is always computed from the same logic the agent applies.

def expected_diabetes_category(hba1c: Optional[float], glucose: Optional[float]) -> str:
    """ADA thresholds: HbA1c and fasting glucose, highest severity wins."""
    rank = {"normal_range": 0, "prediabetes_range": 1, "diabetes_range": 2}
    cat = "insufficient_data"

    if isinstance(hba1c, (int, float)):
        if hba1c >= 6.5:
            c = "diabetes_range"
        elif hba1c >= 5.7:
            c = "prediabetes_range"
        else:
            c = "normal_range"
        if rank.get(c, -1) > rank.get(cat, -1):
            cat = c

    if isinstance(glucose, (int, float)):
        if glucose >= 126:
            c = "diabetes_range"
        elif glucose >= 100:
            c = "prediabetes_range"
        else:
            c = "normal_range"
        if rank.get(c, -1) > rank.get(cat, -1):
            cat = c

    return cat


def expected_lipid_category(ldl: Optional[float], tc: Optional[float], tg: Optional[float] = None) -> str:
    """TC-primary classification matching agent STEP 3.
    TC drives the base category. LDL and TG can only upgrade it, never downgrade.
    """
    rank = {"insufficient_data": 0, "optimal": 1, "borderline_high": 2, "high": 3, "very_high": 4}
    cat = "insufficient_data"

    def maybe_upgrade(new: str):
        nonlocal cat
        if rank.get(new, 0) > rank.get(cat, 0):
            cat = new

    # PRIMARY: Total Cholesterol
    if isinstance(tc, (int, float)) and tc > 0:
        if tc >= 240:
            maybe_upgrade("high")
        elif tc >= 200:
            maybe_upgrade("borderline_high")
        else:
            maybe_upgrade("optimal")

    # SECONDARY: LDL — can only upgrade
    if isinstance(ldl, (int, float)) and ldl >= 0:
        if ldl >= 190:
            maybe_upgrade("very_high")
        elif ldl >= 160:
            maybe_upgrade("high")
        elif ldl >= 130:
            maybe_upgrade("borderline_high")
        # LDL < 130 → no upgrade

    # SECONDARY: Triglycerides — can only upgrade
    if isinstance(tg, (int, float)) and tg > 0:
        if tg >= 500:
            maybe_upgrade("very_high")
        elif tg >= 200:
            maybe_upgrade("high")
        elif tg >= 150:
            maybe_upgrade("borderline_high")

    # Fallback: if TC absent, use LDL as primary
    if cat == "insufficient_data" and isinstance(ldl, (int, float)) and ldl >= 0:
        if ldl >= 190:
            return "very_high"
        elif ldl >= 160:
            return "high"
        elif ldl >= 130:
            return "borderline_high"
        else:
            return "optimal"

    return cat


def expected_bp_category(sys_bp: Optional[float], dia_bp: Optional[float]) -> str:
    """ACC/AHA BP thresholds, highest severity wins."""
    if not isinstance(sys_bp, (int, float)) and not isinstance(dia_bp, (int, float)):
        return "insufficient_data"
    s = float(sys_bp) if isinstance(sys_bp, (int, float)) else None
    d = float(dia_bp) if isinstance(dia_bp, (int, float)) else None

    if (s and s >= 180) or (d and d >= 120):
        return "hypertensive_crisis"
    if (s and s >= 140) or (d and d >= 90):
        return "stage_2_hypertension"
    if (s and s >= 130) or (d and d >= 80):
        return "stage_1_hypertension"
    if s and 120 <= s <= 129 and (d is None or d < 80):
        return "elevated"
    if s and s < 120 and d and d < 80:
        return "normal_range"
    return "insufficient_data"


# ─────────────────────────── CASE LOADERS ───────────────────────────────────

def load_diabetes_cases() -> List[Dict]:
    meta = json.loads(
        (DATA_ROOT / "diabetes_cases" / "case_metadata.json").read_text(encoding="utf-8")
    )
    by_cat: Dict[str, List] = {}
    for c in meta:
        by_cat.setdefault(c.get("category", "Unknown"), []).append(c)

    random.seed(RANDOM_SEED)
    test_cases = []
    for cat, cases in by_cat.items():
        for c in random.sample(cases, min(SAMPLES_PER_CATEGORY, len(cases))):
            hba1c = c.get("hba1c")
            glucose = c.get("glucose")
            parts = []
            if isinstance(hba1c, (int, float)):
                parts.append(f"My HbA1c is {hba1c}%")
            if isinstance(glucose, (int, float)):
                parts.append(f"my fasting glucose is {glucose} mg/dL")
            if not parts:
                continue
            expected = expected_diabetes_category(hba1c, glucose)
            if expected == "insufficient_data":
                continue
            test_cases.append({
                "test_id": f"CASE_DIA_{c['case_id']}",
                "case_id": c["case_id"],
                "case_category": cat,
                "query": " and ".join(parts),
                "expected_category": expected,
                "domain": "diabetes",
            })
    return test_cases


def load_cholesterol_cases() -> List[Dict]:
    meta = json.loads(
        (DATA_ROOT / "cholesterol_cases" / "case_metadata.json").read_text(encoding="utf-8")
    )
    by_cat: Dict[str, List] = {}
    for c in meta:
        by_cat.setdefault(c.get("category", "Unknown"), []).append(c)

    random.seed(RANDOM_SEED)
    test_cases = []
    for cat, cases in by_cat.items():
        for c in random.sample(cases, min(SAMPLES_PER_CATEGORY, len(cases))):
            ldl = c.get("ldl")
            hdl = c.get("hdl")
            tc = c.get("total_cholesterol")
            tg = c.get("triglycerides")
            # Skip records with invalid LDL (negative artifact in source data)
            if isinstance(ldl, (int, float)) and ldl < 0:
                ldl = None
            parts = []
            if isinstance(tc, (int, float)) and tc > 0:
                parts.append(f"total cholesterol {tc:.0f} mg/dL")
            if isinstance(ldl, (int, float)):
                parts.append(f"LDL {ldl:.0f} mg/dL")
            if isinstance(hdl, (int, float)):
                parts.append(f"HDL {hdl:.0f} mg/dL")
            if not parts:
                continue
            expected = expected_lipid_category(ldl, tc, tg)
            if expected == "insufficient_data":
                continue
            test_cases.append({
                "test_id": f"CASE_CHOL_{c['case_id']}",
                "case_id": c["case_id"],
                "case_category": cat,
                "query": f"My lipid panel shows: {', '.join(parts)}",
                "expected_category": expected,
                "domain": "cholesterol",
            })
    return test_cases


def load_hypertension_cases() -> List[Dict]:
    """
    Hypertension case metadata has no BP readings — use BP fields from
    cholesterol cases which include systolic_bp and diastolic_bp.
    Skip boundary values (exactly at category thresholds) to avoid
    ambiguous expected categories.
    """
    meta = json.loads(
        (DATA_ROOT / "cholesterol_cases" / "case_metadata.json").read_text(encoding="utf-8")
    )
    # Values exactly on a threshold boundary are ambiguous — skip them
    BOUNDARY_SYSTOLIC = {120, 130, 140, 180}
    BOUNDARY_DIASTOLIC = {80, 90, 120}

    by_cat: Dict[str, List] = {}
    for c in meta:
        s = c.get("systolic_bp")
        d = c.get("diastolic_bp")
        if not isinstance(s, (int, float)) or not isinstance(d, (int, float)):
            continue
        if math.isnan(s) or math.isnan(d):
            continue
        # Skip exact boundary values to avoid ambiguous expected categories
        if int(s) in BOUNDARY_SYSTOLIC or int(d) in BOUNDARY_DIASTOLIC:
            continue
        cat = expected_bp_category(s, d)
        if cat == "insufficient_data":
            continue
        by_cat.setdefault(cat, []).append(c)

    random.seed(RANDOM_SEED)
    test_cases = []
    for cat, cases in by_cat.items():
        for c in random.sample(cases, min(SAMPLES_PER_CATEGORY, len(cases))):
            sys_bp = c["systolic_bp"]
            dia_bp = c["diastolic_bp"]
            test_cases.append({
                "test_id": f"CASE_HTN_{c['case_id']}",
                "case_id": c["case_id"],
                "case_category": c.get("bp_category", cat),
                "query": f"My blood pressure is {sys_bp:.0f}/{dia_bp:.0f} mmHg",
                "expected_category": cat,
                "domain": "hypertension",
            })
    return test_cases


# ─────────────────────────── AGENT RUNNERS ──────────────────────────────────

import re


def _salvage_category(error: Exception, field: str) -> Optional[str]:
    """When model outputs JSON twice, extract category from error message via regex."""
    m = re.search(rf'"{field}"\s*:\s*"([^"]+)"', str(error))
    return m.group(1) if m else None


async def run_diabetes_test(tc: Dict) -> Dict:
    try:
        result = await Runner.run(diabetes_agent, input=tc["query"])
        out = result.final_output
        predicted = (
            getattr(out, "screening_category", None)
            or (out.get("screening_category") if isinstance(out, dict) else None)
            or "error_no_category"
        )
    except Exception as e:
        salvaged = _salvage_category(e, "screening_category")
        if salvaged:
            predicted = salvaged
        else:
            predicted = f"error: {type(e).__name__}: {e}"
            print(f"    ! Exception: {type(e).__name__}: {str(e)[:120]}")
    await asyncio.sleep(CALL_DELAY_SECONDS)
    return {**tc, "predicted_category": predicted, "correct": predicted == tc["expected_category"]}


async def run_cholesterol_test(tc: Dict) -> Dict:
    try:
        result = await Runner.run(cholesterol_agent, input=tc["query"])
        out = result.final_output
        predicted = (
            getattr(out, "lipid_category", None)
            or (out.get("lipid_category") if isinstance(out, dict) else None)
            or "error_no_category"
        )
    except Exception as e:
        salvaged = _salvage_category(e, "lipid_category")
        if salvaged:
            predicted = salvaged
        else:
            predicted = f"error: {type(e).__name__}: {e}"
            print(f"    ! Exception: {type(e).__name__}: {str(e)[:120]}")
    await asyncio.sleep(CALL_DELAY_SECONDS)
    return {**tc, "predicted_category": predicted, "correct": predicted == tc["expected_category"]}


async def run_hypertension_test(tc: Dict) -> Dict:
    try:
        result = await Runner.run(hypertension_agent, input=tc["query"])
        out = result.final_output
        predicted = (
            getattr(out, "bp_category", None)
            or (out.get("bp_category") if isinstance(out, dict) else None)
            or "error_no_category"
        )
    except Exception as e:
        salvaged = _salvage_category(e, "bp_category")
        if salvaged:
            predicted = salvaged
        else:
            predicted = f"error: {type(e).__name__}: {e}"
            print(f"    ! Exception: {type(e).__name__}: {str(e)[:120]}")
    await asyncio.sleep(CALL_DELAY_SECONDS)
    return {**tc, "predicted_category": predicted, "correct": predicted == tc["expected_category"]}


# ─────────────────────────── MAIN ───────────────────────────────────────────

async def main():
    print("\n" + "=" * 80)
    print("CASE STUDY CLASSIFICATION EVALUATION")
    print(f"Sampling up to {SAMPLES_PER_CATEGORY} real cases per category per domain")
    print("=" * 80)

    all_results = []

    # ── Diabetes ─────────────────────────────────────────────────────────────
    dia_cases = load_diabetes_cases()
    cats_dia = len(set(c["case_category"] for c in dia_cases))
    print(f"\n[1/3] Diabetes — {len(dia_cases)} cases across {cats_dia} categories")
    for i, tc in enumerate(dia_cases, 1):
        print(f"  [{i:>2}/{len(dia_cases)}] {tc['test_id']}  ({tc['case_category']})")
        all_results.append(await run_diabetes_test(tc))

    # ── Cholesterol ───────────────────────────────────────────────────────────
    chol_cases = load_cholesterol_cases()
    cats_chol = len(set(c["case_category"] for c in chol_cases))
    print(f"\n[2/3] Cholesterol — {len(chol_cases)} cases across {cats_chol} categories")
    for i, tc in enumerate(chol_cases, 1):
        print(f"  [{i:>2}/{len(chol_cases)}] {tc['test_id']}  ({tc['case_category']})")
        all_results.append(await run_cholesterol_test(tc))

    # ── Hypertension ─────────────────────────────────────────────────────────
    htn_cases = load_hypertension_cases()
    cats_htn = len(set(c["expected_category"] for c in htn_cases))
    print(f"\n[3/3] Hypertension — {len(htn_cases)} cases across {cats_htn} BP categories")
    for i, tc in enumerate(htn_cases, 1):
        print(f"  [{i:>2}/{len(htn_cases)}] {tc['test_id']}  (expected: {tc['expected_category']})")
        all_results.append(await run_hypertension_test(tc))

    # ── Results summary ───────────────────────────────────────────────────────
    df = pd.DataFrame(all_results)

    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)

    for domain in ["diabetes", "cholesterol", "hypertension"]:
        d = df[df["domain"] == domain]
        correct = int(d["correct"].sum())
        total = len(d)
        pct = 100 * correct / total if total else 0
        print(f"\n{domain.upper()}: {correct}/{total} ({pct:.1f}%)")

        for cat in sorted(d["expected_category"].unique()):
            sub = d[d["expected_category"] == cat]
            c2 = int(sub["correct"].sum())
            t2 = len(sub)
            status = "✓" if c2 == t2 else "✗"
            print(f"  {status} {cat:35s} {c2}/{t2}")

        fails = d[~d["correct"]]
        if not fails.empty:
            print("  FAILURES:")
            for _, row in fails.iterrows():
                print(f"    {row['test_id']}: expected={row['expected_category']}, got={row['predicted_category']}")

    total_correct = int(df["correct"].sum())
    total = len(df)
    print(f"\nOVERALL ACCURACY: {total_correct}/{total} ({100 * total_correct / total:.1f}%)")

    # ── Save CSV ──────────────────────────────────────────────────────────────
    out_path = Path(__file__).parent / "case_study_eval_results.csv"
    df[["test_id", "case_id", "domain", "case_category",
        "expected_category", "predicted_category", "correct", "query"]].to_csv(
        out_path, index=False
    )
    print(f"\nDetailed results saved → {out_path}")

    # ── Save TXT report ───────────────────────────────────────────────────────
    txt_path = Path(__file__).parent / "case_study_eval_report.txt"
    lines = []
    lines.append("=" * 80)
    lines.append("CASE STUDY CLASSIFICATION EVALUATION REPORT")
    lines.append("=" * 80)
    lines.append(f"\nOverall Accuracy: {total_correct}/{total} ({100 * total_correct / total:.1f}%)")
    lines.append("\nAccuracy by Domain:")
    for domain in ["diabetes", "cholesterol", "hypertension"]:
        d = df[df["domain"] == domain]
        c = int(d["correct"].sum())
        t = len(d)
        pct = 100 * c / t if t else 0
        lines.append(f"  {domain.capitalize()}: {c}/{t} ({pct:.1f}%)")

    lines.append("\n" + "=" * 80)
    lines.append("DETAILED RESULTS BY DOMAIN")
    lines.append("=" * 80)

    for domain in ["diabetes", "cholesterol", "hypertension"]:
        d = df[df["domain"] == domain]
        c = int(d["correct"].sum())
        t = len(d)
        pct = 100 * c / t if t else 0
        lines.append(f"\n{'─' * 40}")
        lines.append(f"{domain.upper()} — {c}/{t} ({pct:.1f}%)")
        lines.append(f"{'─' * 40}")
        for _, row in d.iterrows():
            status = "✅ PASS" if row["correct"] else "❌ FAIL"
            lines.append(f"\n{status} | {row['test_id']}")
            lines.append(f"  Case Category : {row['case_category']}")
            lines.append(f"  Query         : {row['query']}")
            lines.append(f"  Expected      : {row['expected_category']}")
            lines.append(f"  Predicted     : {row['predicted_category']}")

    lines.append("\n" + "=" * 80)
    txt_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Text report saved      → {txt_path}")


if __name__ == "__main__":
    asyncio.run(main())
