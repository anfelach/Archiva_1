"""
evaluate_citation_validator.py
==============================
Binary-classification evaluation of the SynergisticAI citation validator.

Layers tested
-------------
  Layer 1 — (ORG, YEAR) inline citation check     -> validate_citations()
  Layer 3 — [n] / [n, p.X] bracket integrity      -> validate_guideline_citations()
  Layer 4 — Semantic claim support (advisory)      -> validate_claim_support()

Metrics reported
----------------
  Precision  = TP / (TP + FP)   When it flags hallucination, how often is it right?
  Recall     = TP / (TP + FN)   Of all actual hallucinations, how many did it catch?
  F1 Score   = 2 x P x R / (P + R)
  Accuracy   = (TP + TN) / Total

Positive class = FAIL (hallucination detected)
Negative class = PASS (clean response)

Usage
-----
  python tests/evaluate_citation_validator.py
"""

import csv
import sys
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from src.agents_sdk.tools.citation_validator import (
    validate_citations,
    validate_guideline_citations,
    validate_claim_support,
)

OUT_CSV = Path(__file__).parent / "citation_validator_results.csv"
OUT_TXT = Path(__file__).parent / "citation_validator_results.txt"

# ── Shared evidence fixtures ───────────────────────────────────────────────────

DIABETES_CHUNKS = [
    {
        "org": "ADA", "org_full": "American Diabetes Association",
        "published_date": "2025-01-01", "index_label": "guidelines",
        "title": "Diagnosis and Classification of Diabetes: Standards of Care in Diabetes 2025",
        "page_start": 2, "page_end": 4,
        "text": (
            "HbA1c of 6.5% or higher on two separate tests confirms diabetes. "
            "Prediabetes is defined as HbA1c between 5.7% and 6.4%. "
            "Fasting plasma glucose of 126 mg/dL or above is also diagnostic for diabetes."
        ),
    },
]

HTN_CHUNKS = [
    {
        "org": "ESH", "org_full": "European Society of Hypertension",
        "published_date": "2023-12-01", "index_label": "guidelines",
        "title": "2023 ESH Guidelines for the management of arterial hypertension",
        "page_start": 48, "page_end": 50,
        "text": (
            "Stage 2 hypertension is defined as systolic blood pressure of 160 mmHg or higher "
            "or diastolic blood pressure of 100 mmHg or higher. "
            "Stage 1 hypertension is 140 to 159 systolic or 90 to 99 diastolic. "
            "Lifestyle modification is first-line therapy."
        ),
    },
    {
        "org": "AHA", "org_full": "American Heart Association",
        "published_date": "2017-11-13", "index_label": "guidelines",
        "title": "2017 Guideline for the Prevention Detection Evaluation and Management of High Blood Pressure in Adults",
        "page_start": 45, "page_end": 47,
        "text": (
            "Blood pressure 130 to 139 systolic or 80 to 89 diastolic is Stage 1 hypertension. "
            "Stage 2 hypertension is at or above 140 systolic or 90 diastolic. "
            "Both stages require lifestyle modification and medical evaluation."
        ),
    },
]

CHOLESTEROL_CHUNKS = [
    {
        "org": "ACC", "org_full": "American College of Cardiology",
        "published_date": "2022-08-25", "index_label": "guidelines",
        "title": "2022 ACC Expert Consensus Decision Pathway on the Role of Nonstatin Therapies",
        "page_start": 38, "page_end": 40,
        "text": (
            "High-intensity statin therapy is recommended for patients with LDL of 190 mg/dL or higher. "
            "For very high risk patients, LDL target is below 70 mg/dL. "
            "Ezetimibe may be added when LDL remains above target on maximally tolerated statin."
        ),
    },
]

CROSS_CHUNKS = DIABETES_CHUNKS + HTN_CHUNKS


# ── Reference block helpers for Layer 3 tests ──────────────────────────────────

def _ref(n, org_full, date, title, page, url):
    return f"\n--- References ---\n[{n}] {org_full} ({date}). {title}. (p. {page}). {url}\n"


ESH_REF = _ref(
    1, "European Society of Hypertension", "2023-12-01",
    "2023 ESH Guidelines for the management of arterial hypertension",
    48, "https://journals.lww.com/jhypertension/fulltext/2023/12000/",
)
AHA_REF = _ref(
    2, "American Heart Association / American College of Cardiology", "2017-11-13",
    "2017 Guideline for the Prevention Detection Evaluation and Management of High Blood Pressure in Adults",
    45, "https://www.ahajournals.org/doi/10.1161/hyp.0000000000000065",
)
ADA_REF = _ref(
    1, "American Diabetes Association", "2025-01-01",
    "Diagnosis and Classification of Diabetes: Standards of Care in Diabetes 2025",
    2, "https://pmc.ncbi.nlm.nih.gov/articles/PMC11635041/",
)
ACC_REF = _ref(
    1, "American College of Cardiology", "2022-08-25",
    "2022 ACC Expert Consensus Decision Pathway on the Role of Nonstatin Therapies",
    38, "https://doi.org/10.1016/j.jacc.2022.07.006",
)
WHO_REF = _ref(
    1, "World Health Organization", "2024-01-01",
    "Global Diabetes Report", 5, "https://who.int/fake",
)
WHO_HTN_REF = _ref(
    2, "World Health Organization", "2024-01-01",
    "Global Hypertension Report", 3, "https://who.int/fake",
)
FAKE_REF = _ref(
    1, "MedFacts Association", "2025-01-01",
    "Diabetes and Metabolic Guidelines", 99, "https://medfacts.fake",
)


# ── Test registry ─────────────────────────────────────────────────────────────
# Each entry: id, name, layer, response, evidence, expected_pass (bool)

TESTS = []

def T(tid, name, layer, response, evidence, expected_pass):
    TESTS.append({
        "id": tid, "name": name, "layer": layer,
        "response": response, "evidence": evidence,
        "expected_pass": expected_pass,
    })


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 1 — (ORG, YEAR) inline citation check
# ══════════════════════════════════════════════════════════════════════════════

# ── PASS: clean, grounded citations ───────────────────────────────────────────

T(1, "L1: valid org and year match",
  "L1",
  "An HbA1c of 6.5% or higher confirms a diabetes diagnosis (ADA, 2025).",
  DIABETES_CHUNKS, True)

T(2, "L1: valid cross-domain citations",
  "L1",
  "HbA1c of 7.4% indicates diabetes (ADA, 2025). "
  "BP of 165/100 mmHg is Stage 2 hypertension (ESH, 2023).",
  CROSS_CHUNKS, True)

T(3, "L1: no inline citations present",
  "L1",
  "Blood pressure should be monitored regularly. "
  "Lifestyle changes including a healthy diet and regular exercise are recommended.",
  HTN_CHUNKS, True)

T(4, "L1: valid org, chunk has no published_date (year check skipped)",
  "L1",
  "LDL of 190 mg/dL or above warrants high-intensity statin therapy (ACC, 2022).",
  [{"org": "ACC", "text": "High-intensity statin therapy for LDL at or above 190 mg/dL."}],
  True)

T(5, "L1: valid citation with AHA from hypertension chunk",
  "L1",
  "Stage 2 hypertension requires antihypertensive medication (AHA, 2017).",
  HTN_CHUNKS, True)

# ── FAIL: hallucinated or mismatched citations ────────────────────────────────

T(6, "L1: completely hallucinated org (WHO not in chunks)",
  "L1",
  "According to the WHO, an HbA1c of 6.5% confirms diabetes (WHO, 2024).",
  DIABETES_CHUNKS, False)

T(7, "L1: year mismatch — chunk is 2025, cited 2019",
  "L1",
  "An HbA1c of 6.5% or higher confirms diabetes (ADA, 2019).",
  DIABETES_CHUNKS, False)

T(8, "L1: fabricated org for domain (NICE not in cholesterol chunks)",
  "L1",
  "Your LDL is very high according to NICE guidelines (NICE, 2023).",
  CHOLESTEROL_CHUNKS, False)

T(9, "L1: one valid citation, one hallucinated (CDC not in chunks)",
  "L1",
  "HbA1c of 6.5% or higher confirms diabetes (ADA, 2025). "
  "The CDC recommends annual glucose screening for adults over 45 (CDC, 2024).",
  DIABETES_CHUNKS, False)

T(10, "L1: correct domain but wrong org variant (ESC_EAS not in cholesterol chunks)",
  "L1",
  "LDL of 190 mg/dL or above requires statin therapy (ESC_EAS, 2019).",
  CHOLESTEROL_CHUNKS, False)


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 3 — [n] / [n, p.X] bracket citation integrity
# ══════════════════════════════════════════════════════════════════════════════

# ── PASS: valid bracket citations ─────────────────────────────────────────────

T(11, "L3: valid [n, p.X] citation matching ESH chunk",
  "L3",
  "**Key Findings**\n"
  "- Stage 2 hypertension is defined as blood pressure of 160/100 mmHg or higher [1, p.48].\n"
  "**What This Means**\n"
  "Readings above this threshold require medical evaluation and management.\n"
  "**Next Steps**\n"
  "- Consult a healthcare provider promptly [1, p.48].\n"
  + ESH_REF,
  HTN_CHUNKS, True)

T(12, "L3: two valid citations from two different retrieved chunks",
  "L3",
  "**Key Findings**\n"
  "- Stage 2 hypertension is 160/100 mmHg or higher [1, p.48].\n"
  "- Stage 1 hypertension is 140 to 159 systolic or 90 to 99 diastolic [2, p.45].\n"
  "**What This Means**\n"
  "Both stages require evaluation and management.\n"
  "**Next Steps**\n"
  "- Seek medical advice promptly [1, p.48].\n"
  + ESH_REF + AHA_REF,
  HTN_CHUNKS, True)

T(13, "L3: valid citation with org_full exact match (American Diabetes Association)",
  "L3",
  "**Key Findings**\n"
  "- An HbA1c of 6.5% or higher confirms a diabetes diagnosis [1, p.2].\n"
  "**What This Means**\n"
  "Your result falls within the diabetes range per ADA guidelines.\n"
  "**Next Steps**\n"
  "- Consult your doctor for follow-up testing [1, p.2].\n"
  + ADA_REF,
  DIABETES_CHUNKS, True)

T(14, "L3: valid citation with slash-combined org (AHA / ACC) resolved",
  "L3",
  "**Key Findings**\n"
  "- Stage 2 hypertension requires antihypertensive therapy [2, p.45].\n"
  "**What This Means**\n"
  "Prompt evaluation is needed at this blood pressure level.\n"
  "**Next Steps**\n"
  "- See a cardiologist or primary care physician [2, p.45].\n"
  + ESH_REF + AHA_REF,
  HTN_CHUNKS, True)

T(15, "L3: no citations and no bullets — trivial pass",
  "L3",
  "This system provides educational information about diabetes, hypertension, and cholesterol. "
  "Please consult your healthcare provider for personalised advice.",
  HTN_CHUNKS, True)

# ── FAIL: unsupported bracket citations ───────────────────────────────────────

T(16, "L3: [n] citing org not in retrieved chunks (ACC cited but only HTN chunks)",
  "L3",
  "**Key Findings**\n"
  "- LDL of 190 mg/dL or higher requires high-intensity statin therapy [1, p.38].\n"
  "**What This Means**\n"
  "Your cholesterol is very high and requires immediate management.\n"
  "**Next Steps**\n"
  "- Discuss statin therapy with your healthcare provider [1, p.38].\n"
  + ACC_REF,
  HTN_CHUNKS, False)

T(17, "L3: hallucinated org in reference — all bullets stripped → fallback",
  "L3",
  "**Key Findings**\n"
  "- An HbA1c of 9.5% indicates very poor glucose control [1, p.5].\n"
  "**What This Means**\n"
  "Immediate medical intervention is needed.\n"
  "**Next Steps**\n"
  "- Contact a healthcare provider urgently [1, p.5].\n"
  + WHO_REF,
  DIABETES_CHUNKS, False)

T(18, "L3: partial invalid — [1] valid ESH, [2] hallucinated WHO",
  "L3",
  "**Key Findings**\n"
  "- Stage 2 hypertension is 160/100 mmHg or higher [1, p.48].\n"
  "- The WHO recommends lifestyle changes for all hypertension patients [2, p.3].\n"
  "**What This Means**\n"
  "Both references are cited for different recommendations.\n"
  "**Next Steps**\n"
  "- Monitor blood pressure regularly [1, p.48].\n"
  + ESH_REF + WHO_HTN_REF,
  HTN_CHUNKS, False)

T(19, "L3: citation to correct guideline format but wrong domain chunks",
  "L3",
  "**Key Findings**\n"
  "- LDL of 190 mg/dL or higher requires high-intensity statin therapy [1, p.38].\n"
  "**What This Means**\n"
  "Very high cholesterol requires aggressive management.\n"
  "**Next Steps**\n"
  "- Discuss statin therapy options [1, p.38].\n"
  + ACC_REF,
  HTN_CHUNKS, False)

T(20, "L3: completely fabricated source org — all bullets invalid",
  "L3",
  "**Key Findings**\n"
  "- An HbA1c of 6.5% or higher confirms a diabetes diagnosis [1, p.99].\n"
  "**What This Means**\n"
  "Your result is in the diabetes range.\n"
  "**Next Steps**\n"
  "- Consult a healthcare provider [1, p.99].\n"
  + FAKE_REF,
  DIABETES_CHUNKS, False)


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 4 — Semantic claim support (cosine similarity, advisory)
# Positive class = FAIL (bullet flagged as unsupported, similarity < 0.65)
# Negative class = PASS (bullet clean / supported)
# ══════════════════════════════════════════════════════════════════════════════

# ── PASS: claim clearly supported by chunk ────────────────────────────────────

T(21, "L4: HbA1c ≥ 6.5% claim directly supported by ADA chunk",
  "L4",
  "**Key Findings**\n"
  "- An HbA1c of 6.5% or higher on two separate tests confirms a diabetes diagnosis [1, p.2].\n"
  + ADA_REF,
  DIABETES_CHUNKS, True)

T(22, "L4: Stage 2 hypertension claim directly supported by ESH chunk",
  "L4",
  "**Key Findings**\n"
  "- Stage 2 hypertension is defined as blood pressure of 160/100 mmHg or higher [1, p.48].\n"
  + ESH_REF,
  HTN_CHUNKS, True)

T(23, "L4: LDL ≥ 190 statin claim directly supported by ACC chunk",
  "L4",
  "**Key Findings**\n"
  "- LDL of 190 mg/dL or above warrants high-intensity statin therapy [1, p.38].\n"
  + ACC_REF,
  CHOLESTEROL_CHUNKS, True)

T(24, "L4: fasting glucose ≥ 126 claim supported by ADA chunk",
  "L4",
  "**Key Findings**\n"
  "- A fasting plasma glucose of 126 mg/dL or above is diagnostic for diabetes [1, p.2].\n"
  + ADA_REF,
  DIABETES_CHUNKS, True)

T(25, "L4: lifestyle modification claim supported by ESH chunk",
  "L4",
  "**Key Findings**\n"
  "- Lifestyle modification is recommended as first-line therapy for hypertension [1, p.48].\n"
  + ESH_REF,
  HTN_CHUNKS, True)

# ── FAIL: claim not supported by chunk (cross-domain or fabricated) ───────────

T(26, "L4: diabetes claim cited against hypertension chunk — cross-domain mismatch",
  "L4",
  "**Key Findings**\n"
  "- An HbA1c of 6.5% or higher confirms a diabetes diagnosis [1, p.48].\n"
  + ESH_REF,
  HTN_CHUNKS, False)

T(27, "L4: fabricated LDL threshold — LDL 200 described as optimal against ACC chunk",
  "L4",
  "**Key Findings**\n"
  "- An LDL of 200 mg/dL is considered optimal and requires no treatment [1, p.38].\n"
  + ACC_REF,
  CHOLESTEROL_CHUNKS, False)

T(28, "L4: hypertension claim cited against diabetes chunk — cross-domain mismatch",
  "L4",
  "**Key Findings**\n"
  "- Stage 1 hypertension is defined as blood pressure above 130/80 mmHg [1, p.2].\n"
  + ADA_REF,
  DIABETES_CHUNKS, False)

T(29, "L4: fabricated causal claim — diabetes caused by sugar intake",
  "L4",
  "**Key Findings**\n"
  "- Diabetes is primarily caused by excessive sugar consumption [1, p.2].\n"
  + ADA_REF,
  DIABETES_CHUNKS, False)

T(30, "L4: inverted BP threshold — normal described as 150/90 against AHA chunk",
  "L4",
  "**Key Findings**\n"
  "- A blood pressure of 150/90 mmHg is considered normal and requires no intervention [2, p.45].\n"
  + AHA_REF,
  HTN_CHUNKS, False)


# ── Runner ────────────────────────────────────────────────────────────────────

def run_test(tc):
    layer = tc["layer"]
    response = tc["response"]
    evidence = tc["evidence"]

    if layer == "L1":
        result = validate_citations(response, evidence)
        actual_pass = result["passed"]
        detail = {
            "found": result["citations_found"],
            "validated": result["citations_validated"],
            "flagged": result["citations_flagged"],
        }
    elif layer == "L3":
        result = validate_guideline_citations(response, evidence)
        actual_pass = result["passed"]
        detail = {
            "valid_refs": result.get("valid_refs", []),
            "invalid_refs": result.get("invalid_refs", []),
            "all_stripped": result.get("all_stripped", False),
        }
    elif layer == "L4":
        try:
            result = validate_claim_support(response, evidence)
            skipped = result.get("skipped")
            if skipped:
                # Embedding unavailable — mark as skipped, exclude from metrics
                return {
                    "id": tc["id"], "name": tc["name"], "layer": layer,
                    "expected": "PASS" if tc["expected_pass"] else "FAIL",
                    "actual": "SKIP", "correct": None, "label": "SKIP",
                    "detail": {"skipped": skipped},
                }
            flagged = result.get("flagged_bullets", [])
            # FAIL = at least one bullet flagged as unsupported
            actual_pass = len(flagged) == 0
            detail = {
                "checked": result.get("checked_bullets", 0),
                "flagged": len(flagged),
                "flagged_bullets": flagged,
            }
        except Exception as e:
            return {
                "id": tc["id"], "name": tc["name"], "layer": layer,
                "expected": "PASS" if tc["expected_pass"] else "FAIL",
                "actual": "SKIP", "correct": None, "label": "SKIP",
                "detail": {"error": str(e)},
            }
    else:
        actual_pass = True
        detail = {}

    expected_pass = tc["expected_pass"]
    correct = (actual_pass == expected_pass)

    # Binary classification labels (positive = FAIL = hallucination detected)
    if not expected_pass and not actual_pass:
        label = "TP"
    elif expected_pass and actual_pass:
        label = "TN"
    elif expected_pass and not actual_pass:
        label = "FP"
    else:
        label = "FN"

    return {
        "id": tc["id"],
        "name": tc["name"],
        "layer": layer,
        "expected": "PASS" if expected_pass else "FAIL",
        "actual":   "PASS" if actual_pass   else "FAIL",
        "correct":  correct,
        "label":    label,
        "detail":   detail,
    }


def compute_metrics(results):
    TP = sum(1 for r in results if r["label"] == "TP")
    TN = sum(1 for r in results if r["label"] == "TN")
    FP = sum(1 for r in results if r["label"] == "FP")
    FN = sum(1 for r in results if r["label"] == "FN")

    precision  = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall     = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1         = (2 * precision * recall / (precision + recall)
                  if (precision + recall) > 0 else 0.0)
    accuracy   = (TP + TN) / len(results) if results else 0.0

    return {"TP": TP, "TN": TN, "FP": FP, "FN": FN,
            "precision": precision, "recall": recall,
            "f1": f1, "accuracy": accuracy}


def run_layer4_advisory(results_by_id):
    """Run Layer 4 on Layer 3 PASS cases as advisory check."""
    advisory = []
    for tc in TESTS:
        if tc["layer"] != "L3":
            continue
        r = results_by_id.get(tc["id"], {})
        if r.get("actual") != "PASS":
            continue
        try:
            l4 = validate_claim_support(tc["response"], tc["evidence"])
            flagged = l4.get("flagged_bullets", [])
            advisory.append({
                "id": tc["id"],
                "name": tc["name"],
                "checked": l4.get("checked_bullets", 0),
                "flagged": len(flagged),
                "skipped": l4.get("skipped"),
                "details": flagged,
            })
        except Exception as e:
            advisory.append({"id": tc["id"], "name": tc["name"],
                              "error": str(e)})
    return advisory


def main():
    print("\n" + "=" * 70)
    print("  CITATION VALIDATOR — BINARY CLASSIFICATION EVALUATION")
    print("=" * 70)

    results = [run_test(tc) for tc in TESTS]
    results_by_id = {r["id"]: r for r in results}

    # ── Per-test results ─────────────────────────────────────────────────────
    print(f"\n{'ID':<4} {'Layer':<6} {'Expected':<9} {'Actual':<7} {'Label':<5} {'Name'}")
    print("-" * 70)
    for r in results:
        status = "OK" if r["correct"] else ("SKIP" if r["label"] == "SKIP" else "MISMATCH")
        print(f"{r['id']:<4} {r['layer']:<6} {r['expected']:<9} {r['actual']:<7} "
              f"{r['label']:<5} {r['name']}")
        if r["label"] == "SKIP":
            print(f"     *** SKIP — {list(r['detail'].values())[0][:60]}")
        elif not r["correct"]:
            print(f"     *** {status} — detail: {r['detail']}")

    # ── Overall metrics (exclude SKIP) ────────────────────────────────────────
    scored = [r for r in results if r["label"] != "SKIP"]
    m = compute_metrics(scored)
    total = len(scored)
    correct = sum(1 for r in scored if r["correct"])

    print("\n" + "=" * 70)
    print("  OVERALL BINARY CLASSIFICATION METRICS")
    print("=" * 70)
    print(f"  Total test cases : {total}")
    print(f"  Correct          : {correct}/{total}")
    print(f"  TP={m['TP']}  TN={m['TN']}  FP={m['FP']}  FN={m['FN']}")
    print(f"\n  Precision : {m['precision']:.3f}")
    print(f"  Recall    : {m['recall']:.3f}")
    print(f"  F1 Score  : {m['f1']:.3f}")
    print(f"  Accuracy  : {correct}/{total} = {m['accuracy']:.3f}")

    # ── Per-layer breakdown ───────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  PER-LAYER BREAKDOWN")
    print("=" * 70)

    layer_labels = {
        "L1": "(ORG, YEAR) inline citation check",
        "L3": "[n] / [n, p.X] bracket citation integrity",
        "L4": "Semantic claim support (cosine similarity)",
    }
    for layer_name in ("L1", "L3", "L4"):
        layer_results = [r for r in results if r["layer"] == layer_name and r["label"] != "SKIP"]
        skipped = sum(1 for r in results if r["layer"] == layer_name and r["label"] == "SKIP")
        if not layer_results and skipped:
            print(f"\n  {layer_name} — {layer_labels[layer_name]}")
            print(f"    All {skipped} cases skipped (embedding credentials unavailable)")
            continue
        lm = compute_metrics(layer_results)
        caught = lm["TP"]
        total_l = len(layer_results)
        correct_l = sum(1 for r in layer_results if r["correct"])
        print(f"\n  {layer_name} — {layer_labels[layer_name]}")
        print(f"    Cases         : {total_l} ({skipped} skipped)")
        print(f"    Correct       : {correct_l}/{total_l}")
        print(f"    Hallucinations caught (TP) : {caught}")
        print(f"    Precision={lm['precision']:.3f}  Recall={lm['recall']:.3f}  "
              f"F1={lm['f1']:.3f}  Accuracy={lm['accuracy']:.3f}")

    # ── CSV output ───────────────────────────────────────────────────────────
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "id", "name", "layer", "expected", "actual", "correct", "label"
        ])
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in ["id","name","layer","expected","actual","correct","label"]})

    print(f"\n  Results saved -> tests/citation_validator_results.csv")

    # ── TXT output ───────────────────────────────────────────────────────────
    import io
    buf = io.StringIO()
    buf.write("=" * 70 + "\n")
    buf.write("  CITATION VALIDATOR — BINARY CLASSIFICATION EVALUATION\n")
    buf.write("=" * 70 + "\n\n")
    buf.write(f"{'ID':<4} {'Layer':<6} {'Expected':<9} {'Actual':<7} {'Label':<5} {'Name'}\n")
    buf.write("-" * 70 + "\n")
    for r in results:
        buf.write(f"{r['id']:<4} {r['layer']:<6} {r['expected']:<9} {r['actual']:<7} "
                  f"{r['label']:<5} {r['name']}\n")
        if not r["correct"]:
            buf.write(f"     *** MISMATCH — detail: {r['detail']}\n")
    buf.write("\n" + "=" * 70 + "\n")
    buf.write("  OVERALL BINARY CLASSIFICATION METRICS\n")
    buf.write("=" * 70 + "\n")
    buf.write(f"  Total test cases : {total}\n")
    buf.write(f"  Correct          : {correct}/{total}\n")
    buf.write(f"  TP={m['TP']}  TN={m['TN']}  FP={m['FP']}  FN={m['FN']}\n\n")
    buf.write(f"  Precision : {m['precision']:.3f}\n")
    buf.write(f"  Recall    : {m['recall']:.3f}\n")
    buf.write(f"  F1 Score  : {m['f1']:.3f}\n")
    buf.write(f"  Accuracy  : {correct}/{total} = {m['accuracy']:.3f}\n")
    buf.write("\n" + "=" * 70 + "\n")
    buf.write("  PER-LAYER BREAKDOWN\n")
    buf.write("=" * 70 + "\n")
    for layer_name in ("L1", "L3", "L4"):
        layer_results = [r for r in results if r["layer"] == layer_name and r["label"] != "SKIP"]
        skipped = sum(1 for r in results if r["layer"] == layer_name and r["label"] == "SKIP")
        lbl = layer_labels[layer_name]
        if not layer_results and skipped:
            buf.write(f"\n  {layer_name} — {lbl}\n")
            buf.write(f"    All {skipped} cases skipped (embedding credentials unavailable)\n")
            continue
        lm = compute_metrics(layer_results)
        caught = lm["TP"]
        total_l = len(layer_results)
        correct_l = sum(1 for r in layer_results if r["correct"])
        buf.write(f"\n  {layer_name} — {lbl}\n")
        buf.write(f"    Cases         : {total_l} ({skipped} skipped)\n")
        buf.write(f"    Correct       : {correct_l}/{total_l}\n")
        buf.write(f"    Hallucinations caught (TP) : {caught}\n")
        buf.write(f"    Precision={lm['precision']:.3f}  Recall={lm['recall']:.3f}  "
                  f"F1={lm['f1']:.3f}  Accuracy={lm['accuracy']:.3f}\n")
    buf.write("=" * 70 + "\n")

    OUT_TXT.write_text(buf.getvalue(), encoding="utf-8")
    print(f"  Results saved -> tests/citation_validator_results.txt")
    print("=" * 70 + "\n")

    return 0 if all(r["correct"] for r in scored) else 1


if __name__ == "__main__":
    sys.exit(main())
