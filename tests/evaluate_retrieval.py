# tests/evaluate_retrieval.py
"""
RAG Retrieval Evaluation Script
================================
Measures how well the FAISS indexes retrieve the correct sources.

Metrics:
  - Recall@K  : Does the correct source appear in the top K results?
  - MRR       : Mean Reciprocal Rank (how high up is the correct result?)
  - Hit Rate  : % of queries where at least 1 correct source was found

Usage:
  cd c:\\Users\\Hend\\OneDrive\\Desktop\\Capstone
  python tests/evaluate_retrieval.py

Output:
  - Per-domain results printed to console
  - Overall results printed to console
  - Full results saved to tests/eval_results.json
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import List, Dict, Optional

# Fix Windows console encoding for special characters
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import faiss
from openai import AzureOpenAI
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
INDEX_ROOT = ROOT / "index"
RESULTS_FILE = Path(__file__).resolve().parent / "eval_results.json"

# ---------------------------------------------------------------------------
# Test Question Set  (60 questions — 20 per domain)
# Each question has:
#   query              : the natural-language question
#   domain             : which domain index to search
#   index_type         : "guidelines" or "cases"
#   expected_source_ids: list of source_ids that SHOULD appear in top results
#   topic              : short label for the report
# ---------------------------------------------------------------------------
TEST_QUESTIONS: List[Dict] = [

    # ── DIABETES (8 questions) ──────────────────────────────────────────────
    {
        "query": "What is the HbA1c target for most non-pregnant adults with diabetes?",
        "domain": "diabetes",
        "index_type": "guidelines",
        "expected_source_ids": ["ADA_DIA_003"],
        "topic": "Glycemic targets",
    },
    {
        "query": "When should metformin be started and what is the recommended first-line treatment for type 2 diabetes?",
        "domain": "diabetes",
        "index_type": "guidelines",
        "expected_source_ids": ["ADA_DIA_002"],
        "topic": "First-line pharmacotherapy",
    },
    {
        "query": "What are the ADA diagnostic criteria for diabetes using HbA1c and fasting glucose?",
        "domain": "diabetes",
        "index_type": "guidelines",
        "expected_source_ids": ["ADA_DIA_001"],
        "topic": "Diagnosis and classification",
    },
    {
        "query": "How should blood pressure and cardiovascular risk be managed in patients with diabetes?",
        "domain": "diabetes",
        "index_type": "guidelines",
        "expected_source_ids": ["ADA_DIA_004"],
        "topic": "CVD risk management in diabetes",
    },
    {
        "query": "What are the symptoms and risk factors for developing type 2 diabetes?",
        "domain": "diabetes",
        "index_type": "guidelines",
        "expected_source_ids": ["CDC_DIA_001", "WHO_DIA_001"],
        "topic": "Symptoms and risk factors",
    },
    {
        "query": "What does the A1C test measure and how is it used to monitor diabetes?",
        "domain": "diabetes",
        "index_type": "guidelines",
        "expected_source_ids": ["CDC_DIA_002"],
        "topic": "A1C monitoring",
    },
    {
        "query": "What is the role of insulin resistance and beta cell dysfunction in type 2 diabetes pathophysiology?",
        "domain": "diabetes",
        "index_type": "guidelines",
        "expected_source_ids": ["MDPI_DIA_001"],
        "topic": "Pathophysiology",
    },
    {
        "query": "What are the main complications of type 2 diabetes including retinopathy, nephropathy and neuropathy?",
        "domain": "diabetes",
        "index_type": "guidelines",
        "expected_source_ids": ["MDPI_DIA_002"],
        "topic": "Complications",
    },

    # ── HYPERTENSION (8 questions) ──────────────────────────────────────────
    {
        "query": "What blood pressure targets does the WHO recommend for adults with hypertension?",
        "domain": "hypertension",
        "index_type": "guidelines",
        "expected_source_ids": ["WHO_HTN_001"],
        "topic": "WHO BP targets",
    },
    {
        "query": "What are the 2023 European Society of Hypertension guidelines for blood pressure management?",
        "domain": "hypertension",
        "index_type": "guidelines",
        "expected_source_ids": ["ESH_HTN_001"],
        "topic": "ESH 2023 guidelines",
    },
    {
        "query": "How does NICE recommend diagnosing hypertension using ambulatory blood pressure monitoring?",
        "domain": "hypertension",
        "index_type": "guidelines",
        "expected_source_ids": ["NICE_HTN_001"],
        "topic": "NICE diagnosis and ABPM",
    },
    {
        "query": "What blood pressure threshold requires treatment according to AHA and ACC guidelines?",
        "domain": "hypertension",
        "index_type": "guidelines",
        "expected_source_ids": ["AHA_HTN_002"],
        "topic": "AHA/ACC treatment thresholds",
    },
    {
        "query": "What lifestyle modifications are recommended to lower blood pressure?",
        "domain": "hypertension",
        "index_type": "guidelines",
        "expected_source_ids": ["AHA_HTN_002", "WHO_HTN_001", "NICE_HTN_001"],
        "topic": "Lifestyle modifications",
    },
    {
        "query": "What is the role of the renin-angiotensin-aldosterone system in the pathophysiology of hypertension?",
        "domain": "hypertension",
        "index_type": "guidelines",
        "expected_source_ids": ["MDPI_HTN_001"],
        "topic": "RAAS pathophysiology",
    },
    {
        "query": "What is the mosaic theory of hypertension and what biological mechanisms does it involve?",
        "domain": "hypertension",
        "index_type": "guidelines",
        "expected_source_ids": ["AHA_HTN_001"],
        "topic": "Mosaic theory",
    },
    {
        "query": "How should resistant hypertension be managed when blood pressure remains uncontrolled on multiple medications?",
        "domain": "hypertension",
        "index_type": "guidelines",
        "expected_source_ids": ["ESH_HTN_001", "AHA_HTN_002"],
        "topic": "Resistant hypertension",
    },

    # ── CHOLESTEROL (8 questions) ───────────────────────────────────────────
    {
        "query": "What LDL cholesterol targets does the AHA/ACC guideline recommend for high-risk patients?",
        "domain": "cholesterol",
        "index_type": "guidelines",
        "expected_source_ids": ["AHAACC_CHOL_001"],
        "topic": "AHA/ACC LDL targets",
    },
    {
        "query": "What are the ESC/EAS recommended LDL targets for very high cardiovascular risk patients?",
        "domain": "cholesterol",
        "index_type": "guidelines",
        "expected_source_ids": ["ESC_CHOL_001"],
        "topic": "ESC/EAS LDL targets",
    },
    {
        "query": "When should PCSK9 inhibitors or ezetimibe be used as nonstatin therapy for LDL lowering?",
        "domain": "cholesterol",
        "index_type": "guidelines",
        "expected_source_ids": ["ACC_CHOL_001"],
        "topic": "Nonstatin therapies",
    },
    {
        "query": "How does NICE recommend assessing cardiovascular disease risk before starting statins?",
        "domain": "cholesterol",
        "index_type": "guidelines",
        "expected_source_ids": ["NICE_CHOL_001"],
        "topic": "NICE CVD risk assessment",
    },
    {
        "query": "How is familial hypercholesterolemia diagnosed and managed including cascade testing?",
        "domain": "cholesterol",
        "index_type": "guidelines",
        "expected_source_ids": ["NICE_CHOL_002"],
        "topic": "Familial hypercholesterolemia",
    },
    {
        "query": "What dietary and lifestyle interventions are recommended to manage dyslipidemia?",
        "domain": "cholesterol",
        "index_type": "guidelines",
        "expected_source_ids": ["MDPI_CHOL_001"],
        "topic": "Lifestyle and nutrition for dyslipidemia",
    },
    {
        "query": "How should hypertriglyceridemia be managed to reduce ASCVD risk?",
        "domain": "cholesterol",
        "index_type": "guidelines",
        "expected_source_ids": ["ACC_CHOL_002"],
        "topic": "Hypertriglyceridemia management",
    },
    {
        "query": "What is the global burden of high LDL cholesterol and what policies does the World Heart Federation recommend?",
        "domain": "cholesterol",
        "index_type": "guidelines",
        "expected_source_ids": ["WHF_CHOL_001"],
        "topic": "Global cholesterol policy",
    },
    # ── DIABETES — NEW QUESTIONS (12 more = 20 total) ───────────────────────
    {"query": "Is an HbA1c of exactly 6.5% considered diabetes or prediabetes according to ADA?",
     "domain": "diabetes", "index_type": "guidelines",
     "expected_source_ids": ["ADA_DIA_001"], "topic": "Borderline HbA1c threshold"},
    {"query": "A patient reports frequent urination, excessive thirst, and blurred vision. What condition should be investigated?",
     "domain": "diabetes", "index_type": "guidelines",
     "expected_source_ids": ["CDC_DIA_001", "WHO_DIA_001"], "topic": "Symptom-only: polyuria and polydipsia"},
    {"query": "A patient reports unexpected weight loss and constant hunger. Are these common signs of diabetes?",
     "domain": "diabetes", "index_type": "guidelines",
     "expected_source_ids": ["CDC_DIA_001", "WHO_DIA_001", "ADA_DIA_001"], "topic": "Symptom-only: weight loss and hunger"},
    {"query": "A fasting blood glucose of 100 mg/dL — is that normal or impaired according to ADA guidelines?",
     "domain": "diabetes", "index_type": "guidelines",
     "expected_source_ids": ["ADA_DIA_001"], "topic": "Borderline fasting glucose 100 mg/dL"},
    {"query": "What is impaired glucose tolerance and how is it different from prediabetes?",
     "domain": "diabetes", "index_type": "guidelines",
     "expected_source_ids": ["ADA_DIA_001", "WHO_DIA_001"], "topic": "Ambiguous: IGT vs prediabetes"},
    {"query": "A patient has HbA1c of 7.8% and fasting glucose of 145 mg/dL. What are the glycemic targets according to ADA?",
     "domain": "diabetes", "index_type": "guidelines",
     "expected_source_ids": ["ADA_DIA_003"], "topic": "Multi-criteria glycemic targets"},
    {"query": "A patient has slow-healing wounds and frequent skin infections. What metabolic condition should be screened?",
     "domain": "diabetes", "index_type": "guidelines",
     "expected_source_ids": ["CDC_DIA_001", "ADA_DIA_001"], "topic": "Symptom-only: wound healing issues"},
    {"query": "How frequently should HbA1c be monitored to determine if a patient is meeting glycemic targets?",
     "domain": "diabetes", "index_type": "guidelines",
     "expected_source_ids": ["CDC_DIA_002", "ADA_DIA_003"], "topic": "A1C monitoring frequency"},
    {"query": "What glucose-lowering medications beyond metformin are recommended for patients with type 2 diabetes and established CVD?",
     "domain": "diabetes", "index_type": "guidelines",
     "expected_source_ids": ["ADA_DIA_002", "ADA_DIA_004"], "topic": "CVD-focused pharmacotherapy"},
    {"query": "What is glucotoxicity and how does it impair beta cell function in type 2 diabetes?",
     "domain": "diabetes", "index_type": "guidelines",
     "expected_source_ids": ["MDPI_DIA_001", "MDPI_DIA_002"], "topic": "Glucotoxicity and beta cells"},
    {"query": "How does diabetic kidney disease develop and how is microalbuminuria used to detect it?",
     "domain": "diabetes", "index_type": "guidelines",
     "expected_source_ids": ["MDPI_DIA_002"], "topic": "Diabetic nephropathy markers"},
    {"query": "What does the WHO say about the global prevalence of diabetes and prevention strategies?",
     "domain": "diabetes", "index_type": "guidelines",
     "expected_source_ids": ["WHO_DIA_001"], "topic": "WHO diabetes global burden"},

    # ── HYPERTENSION — NEW QUESTIONS (12 more = 20 total) ───────────────────
    {"query": "Is a blood pressure reading of 130/80 mmHg elevated or Stage 1 hypertension under AHA/ACC 2017 guidelines?",
     "domain": "hypertension", "index_type": "guidelines",
     "expected_source_ids": ["AHA_HTN_002"], "topic": "Borderline BP 130/80"},
    {"query": "A patient reports frequent morning headaches and occasional nosebleeds with no other history. What condition should be suspected?",
     "domain": "hypertension", "index_type": "guidelines",
     "expected_source_ids": ["WHO_HTN_001", "NICE_HTN_001"], "topic": "Symptom-only: headache and nosebleed"},
    {"query": "What symptoms might suggest dangerously high blood pressure requiring emergency evaluation?",
     "domain": "hypertension", "index_type": "guidelines",
     "expected_source_ids": ["ESH_HTN_001", "AHA_HTN_002"], "topic": "Symptom-only: hypertensive crisis symptoms"},
    {"query": "What is the difference between primary essential hypertension and secondary hypertension?",
     "domain": "hypertension", "index_type": "guidelines",
     "expected_source_ids": ["ESH_HTN_001", "AHA_HTN_001"], "topic": "Ambiguous: primary vs secondary HTN"},
    {"query": "A patient with blood pressure 148/95 mmHg and type 2 diabetes — what BP target should be achieved?",
     "domain": "hypertension", "index_type": "guidelines",
     "expected_source_ids": ["AHA_HTN_002", "ESH_HTN_001"], "topic": "Multi-criteria: HTN + diabetes BP target"},
    {"query": "What is white-coat hypertension and how should it be diagnosed using ambulatory monitoring?",
     "domain": "hypertension", "index_type": "guidelines",
     "expected_source_ids": ["NICE_HTN_001", "ESH_HTN_001"], "topic": "White-coat hypertension and ABPM"},
    {"query": "What are the first-line antihypertensive medication classes recommended by AHA/ACC?",
     "domain": "hypertension", "index_type": "guidelines",
     "expected_source_ids": ["AHA_HTN_002", "WHO_HTN_001"], "topic": "First-line antihypertensive drugs"},
    {"query": "How does the renin-angiotensin system contribute to blood pressure regulation?",
     "domain": "hypertension", "index_type": "guidelines",
     "expected_source_ids": ["MDPI_HTN_001", "AHA_HTN_001"], "topic": "Renin-angiotensin and BP regulation"},
    {"query": "What endothelial and vascular changes occur in patients with chronic hypertension?",
     "domain": "hypertension", "index_type": "guidelines",
     "expected_source_ids": ["AHA_HTN_001", "MDPI_HTN_001"], "topic": "Vascular changes in chronic HTN"},
    {"query": "How much can the DASH diet lower systolic blood pressure according to clinical evidence?",
     "domain": "hypertension", "index_type": "guidelines",
     "expected_source_ids": ["AHA_HTN_002", "ESH_HTN_001"], "topic": "DASH diet and BP reduction"},
    {"query": "What does the WHO recommend as the population-level blood pressure target to reduce cardiovascular mortality?",
     "domain": "hypertension", "index_type": "guidelines",
     "expected_source_ids": ["WHO_HTN_001"], "topic": "WHO global BP targets"},
    {"query": "How should isolated systolic hypertension in older adults be managed according to ESH guidelines?",
     "domain": "hypertension", "index_type": "guidelines",
     "expected_source_ids": ["ESH_HTN_001"], "topic": "Isolated systolic HTN in elderly"},

    # ── CHOLESTEROL — NEW QUESTIONS (12 more = 20 total) ────────────────────
    {"query": "What LDL-C target is recommended for a patient who has already had a heart attack?",
     "domain": "cholesterol", "index_type": "guidelines",
     "expected_source_ids": ["AHAACC_CHOL_001", "ESC_CHOL_001"], "topic": "LDL target after MI (secondary prevention)"},
    {"query": "A patient has an LDL of 190 mg/dL with no other risk factors. What does this threshold mean per guidelines?",
     "domain": "cholesterol", "index_type": "guidelines",
     "expected_source_ids": ["AHAACC_CHOL_001", "ESC_CHOL_001"], "topic": "Borderline LDL 190 mg/dL threshold"},
    {"query": "A patient reports yellowish deposits around their eyelids. What lipid disorder does this suggest?",
     "domain": "cholesterol", "index_type": "guidelines",
     "expected_source_ids": ["NICE_CHOL_002", "ESC_CHOL_001"], "topic": "Symptom-only: xanthomas and xanthelasma"},
    {"query": "A patient has leg pain that occurs when walking but resolves with rest. What vascular condition is associated with high cholesterol?",
     "domain": "cholesterol", "index_type": "guidelines",
     "expected_source_ids": ["ESC_CHOL_001", "AHAACC_CHOL_001"], "topic": "Symptom-only: peripheral artery disease"},
    {"query": "What is the difference between ASCVD risk and absolute cardiovascular risk?",
     "domain": "cholesterol", "index_type": "guidelines",
     "expected_source_ids": ["AHAACC_CHOL_001", "NICE_CHOL_001", "ESC_CHOL_001"], "topic": "Ambiguous: ASCVD vs absolute CV risk"},
    {"query": "A patient has LDL 175, HDL 38, triglycerides 250, and is diabetic. What is the overall lipid risk?",
     "domain": "cholesterol", "index_type": "guidelines",
     "expected_source_ids": ["ESC_CHOL_001", "AHAACC_CHOL_001", "ACC_CHOL_002"], "topic": "Multi-criteria: full lipid panel + diabetes"},
    {"query": "What intensity of statin therapy is recommended for patients at very high cardiovascular risk?",
     "domain": "cholesterol", "index_type": "guidelines",
     "expected_source_ids": ["AHAACC_CHOL_001", "ESC_CHOL_001", "ACC_CHOL_001"], "topic": "High-intensity statin therapy"},
    {"query": "When is ezetimibe added to statin therapy and what LDL reduction does it provide?",
     "domain": "cholesterol", "index_type": "guidelines",
     "expected_source_ids": ["ACC_CHOL_001", "AHAACC_CHOL_001", "ESC_CHOL_001"], "topic": "Ezetimibe add-on therapy"},
    {"query": "What are the Dutch Lipid Clinic Network criteria for diagnosing familial hypercholesterolemia?",
     "domain": "cholesterol", "index_type": "guidelines",
     "expected_source_ids": ["NICE_CHOL_002"], "topic": "FH Dutch Clinic criteria"},
    {"query": "How effectively does dietary change alone reduce LDL cholesterol without medication?",
     "domain": "cholesterol", "index_type": "guidelines",
     "expected_source_ids": ["MDPI_CHOL_001", "AHAACC_CHOL_001"], "topic": "Dietary LDL reduction potential"},
    {"query": "At what triglyceride level does pancreatitis risk become a concern and what treatment is recommended?",
     "domain": "cholesterol", "index_type": "guidelines",
     "expected_source_ids": ["ACC_CHOL_002", "AHAACC_CHOL_001"], "topic": "Triglycerides and pancreatitis risk"},
    {"query": "What is the estimated global mortality attributable to elevated LDL cholesterol according to the World Heart Federation?",
     "domain": "cholesterol", "index_type": "guidelines",
     "expected_source_ids": ["WHF_CHOL_001"], "topic": "Global LDL mortality burden"},

]

# ---------------------------------------------------------------------------
# Retrieval helpers
# ---------------------------------------------------------------------------

def load_index(domain: str, index_type: str):
    """Load FAISS index and metadata for a domain/type combination."""
    index_dir = INDEX_ROOT / domain / index_type
    faiss_path = index_dir / "index.faiss"
    meta_path = index_dir / "meta.jsonl"

    if not faiss_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Index not found: {index_dir}\n"
            f"Run: python src/indexing/build_index.py --domain {domain}"
        )

    index = faiss.read_index(str(faiss_path))
    with meta_path.open("r", encoding="utf-8") as f:
        meta_rows = [json.loads(line) for line in f]

    return index, meta_rows


def embed_query(query: str, client: AzureOpenAI, deployment: str) -> np.ndarray:
    """Embed a single query string using Azure OpenAI."""
    response = client.embeddings.create(input=[query], model=deployment)
    return np.array([response.data[0].embedding], dtype=np.float32)


def retrieve_top_k(
    query: str,
    index,
    meta_rows: List[Dict],
    client: AzureOpenAI,
    deployment: str,
    k: int = 5,
) -> List[Dict]:
    """Retrieve top-k chunks for a query. Returns list of metadata dicts with rank."""
    qv = embed_query(query, client, deployment)
    scores, ids = index.search(qv, k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], ids[0]), start=1):
        if idx == -1:
            continue
        result = dict(meta_rows[idx])
        result["_score"] = float(score)
        result["_rank"] = rank
        results.append(result)
    return results


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def recall_at_k(retrieved: List[Dict], expected_ids: List[str], k: int) -> float:
    """1.0 if any expected source_id appears in top-k results, else 0.0."""
    top_k_ids = {r["source_id"] for r in retrieved[:k]}
    return 1.0 if any(eid in top_k_ids for eid in expected_ids) else 0.0


def reciprocal_rank(retrieved: List[Dict], expected_ids: List[str]) -> float:
    """1/rank of the first correct result, or 0.0 if none found."""
    for r in retrieved:
        if r["source_id"] in expected_ids:
            return 1.0 / r["_rank"]
    return 0.0


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def run_evaluation():
    load_dotenv()

    # Azure embedding client
    client = AzureOpenAI(
        api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
        azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT"),
        api_version=os.getenv("AZURE_EMBEDDING_API_VERSION"),
    )
    deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
    if not deployment:
        raise ValueError("Missing AZURE_EMBEDDING_DEPLOYMENT in .env")

    # Cache loaded indexes so we don't reload the same one repeatedly
    index_cache: Dict[str, tuple] = {}

    # Per-question results
    all_results = []

    print("\n" + "=" * 65)
    print("  RAG RETRIEVAL EVALUATION")
    print("  Medical Multi-Domain System — Capstone Project")
    print("=" * 65)
    print(f"  Total questions : {len(TEST_QUESTIONS)}")
    print(f"  Domains         : diabetes, hypertension, cholesterol")
    print(f"  Index type      : guidelines")
    print("=" * 65 + "\n")

    for i, q in enumerate(TEST_QUESTIONS, start=1):
        domain = q["domain"]
        index_type = q["index_type"]
        cache_key = f"{domain}/{index_type}"

        # Load index (cached)
        if cache_key not in index_cache:
            print(f"  [Loading] {cache_key} index...")
            index_cache[cache_key] = load_index(domain, index_type)

        index, meta_rows = index_cache[cache_key]

        # Retrieve top 5
        retrieved = retrieve_top_k(q["query"], index, meta_rows, client, deployment, k=5)

        # Compute metrics
        r1 = recall_at_k(retrieved, q["expected_source_ids"], k=1)
        r3 = recall_at_k(retrieved, q["expected_source_ids"], k=3)
        r5 = recall_at_k(retrieved, q["expected_source_ids"], k=5)
        rr = reciprocal_rank(retrieved, q["expected_source_ids"])

        # Find what was actually retrieved (top 3 source IDs)
        top3_ids = [r["source_id"] for r in retrieved[:3]]
        hit = r5 > 0

        result = {
            "question_id": i,
            "domain": domain,
            "topic": q["topic"],
            "query": q["query"],
            "expected_source_ids": q["expected_source_ids"],
            "top3_retrieved": top3_ids,
            "recall_at_1": r1,
            "recall_at_3": r3,
            "recall_at_5": r5,
            "reciprocal_rank": rr,
            "hit": hit,
        }
        all_results.append(result)

        # Progress indicator
        status = "✓" if hit else "✗"
        print(f"  Q{i:02d} [{status}] [{domain[:4].upper()}] {q['topic']}")
        if not hit:
            print(f"       Expected : {q['expected_source_ids']}")
            print(f"       Got      : {top3_ids}")

        # Small delay to be kind to the API
        time.sleep(0.3)

    # ── Per-domain summary ──────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  RESULTS BY DOMAIN")
    print("=" * 65)

    domain_order = ["diabetes", "hypertension", "cholesterol"]
    domain_summaries = {}

    for domain in domain_order:
        domain_results = [r for r in all_results if r["domain"] == domain]
        n = len(domain_results)
        if n == 0:
            continue

        avg_r1  = sum(r["recall_at_1"]      for r in domain_results) / n
        avg_r3  = sum(r["recall_at_3"]      for r in domain_results) / n
        avg_r5  = sum(r["recall_at_5"]      for r in domain_results) / n
        avg_mrr = sum(r["reciprocal_rank"]  for r in domain_results) / n
        hit_rate = sum(r["hit"]             for r in domain_results) / n

        domain_summaries[domain] = {
            "n": n,
            "recall_at_1": avg_r1,
            "recall_at_3": avg_r3,
            "recall_at_5": avg_r5,
            "mrr": avg_mrr,
            "hit_rate": hit_rate,
        }

        print(f"\n  [{domain.upper()}]  ({n} questions)")
        print(f"    Recall@1  : {avg_r1 * 100:5.1f}%")
        print(f"    Recall@3  : {avg_r3 * 100:5.1f}%")
        print(f"    Recall@5  : {avg_r5 * 100:5.1f}%")
        print(f"    MRR       : {avg_mrr:.3f}")
        print(f"    Hit Rate  : {hit_rate * 100:5.1f}%")

    # ── Overall summary ─────────────────────────────────────────────────────
    n_total = len(all_results)
    overall = {
        "recall_at_1": sum(r["recall_at_1"]     for r in all_results) / n_total,
        "recall_at_3": sum(r["recall_at_3"]     for r in all_results) / n_total,
        "recall_at_5": sum(r["recall_at_5"]     for r in all_results) / n_total,
        "mrr":         sum(r["reciprocal_rank"] for r in all_results) / n_total,
        "hit_rate":    sum(r["hit"]             for r in all_results) / n_total,
    }

    print("\n" + "=" * 65)
    print(f"  OVERALL  ({n_total} questions across all domains)")
    print("=" * 65)
    print(f"    Recall@1  : {overall['recall_at_1'] * 100:5.1f}%")
    print(f"    Recall@3  : {overall['recall_at_3'] * 100:5.1f}%")
    print(f"    Recall@5  : {overall['recall_at_5'] * 100:5.1f}%")
    print(f"    MRR       : {overall['mrr']:.3f}")
    print(f"    Hit Rate  : {overall['hit_rate'] * 100:5.1f}%")
    print("=" * 65)

    # ── Save results ────────────────────────────────────────────────────────
    output = {
        "metadata": {
            "total_questions": n_total,
            "domains": domain_order,
            "k_values_evaluated": [1, 3, 5],
            "embedding_model": deployment,
        },
        "overall": overall,
        "by_domain": domain_summaries,
        "per_question": all_results,
    }

    with RESULTS_FILE.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved to: {RESULTS_FILE}")
    print()

    return overall


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Ensure we run from the project root so relative paths work
    project_root = Path(__file__).resolve().parent.parent
    os.chdir(project_root)

    try:
        results = run_evaluation()
        # Exit with non-zero if hit rate is very low (useful for CI)
        if results["hit_rate"] < 0.5:
            print("  [WARNING] Hit rate below 50% — check index quality.")
            sys.exit(1)
        sys.exit(0)
    except FileNotFoundError as e:
        print(f"\n  [ERROR] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n  [ERROR] Unexpected error: {e}")
        raise
