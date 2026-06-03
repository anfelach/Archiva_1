"""
tests/indexing/chunk_size_experiment.py
========================================
Chunk Size Experiment for SynergisticAI — All 3 Domains
Tests how different chunk sizes affect retrieval quality.

Chunk sizes tested: 500, 800, 1000 (current), 1500 characters
Domains: diabetes, hypertension, cholesterol (8 ground-truth questions each)
Metrics: Recall@1, Recall@3, Hit Rate@5, MRR

Usage:
    cd c:\\Users\\Hend\\OneDrive\\Desktop\\Capstone
    python tests/indexing/chunk_size_experiment.py

Output:
    - Per-domain + overall comparison table
    - tests/indexing/chunk_experiment_results.json
    - tests/indexing/chunk_experiment_chart.png
"""

import os
import sys
import json
import time
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# tests/indexing/ → tests/ → Capstone root
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import faiss
from openai import AzureOpenAI
from dotenv import load_dotenv

from src.indexing.build_index import (
    read_pdf_pages,
    split_into_paragraphs,
    chunk_paragraph_stream,
    embed_with_azure,
    is_excluded,
)

load_dotenv()

# ─────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────

CHUNK_SIZES = [
    (500,  75),
    (800,  120),
    (1000, 150),   # current default for guidelines
    (1500, 225),
]

DATA_ROOT    = ROOT / "data" / "raw"
RESULTS_FILE = ROOT / "tests" / "indexing" / "chunk_experiment_results.json"
CHART_FILE   = ROOT / "tests" / "indexing" / "chunk_experiment_chart.png"

# ─────────────────────────────────────────────────────────
# GROUND-TRUTH TEST QUESTIONS — ALL 3 DOMAINS
# ─────────────────────────────────────────────────────────

TEST_QUESTIONS = {
    "diabetes": [
        {"query": "What is the HbA1c target for most non-pregnant adults with diabetes?",
         "expected": ["ADA_DIA_003"], "topic": "Glycemic targets"},
        {"query": "When should metformin be started and what is the recommended first-line treatment for type 2 diabetes?",
         "expected": ["ADA_DIA_002"], "topic": "First-line pharmacotherapy"},
        {"query": "What are the ADA diagnostic criteria for diabetes using HbA1c and fasting glucose?",
         "expected": ["ADA_DIA_001"], "topic": "Diagnosis"},
        {"query": "How should blood pressure and cardiovascular risk be managed in patients with diabetes?",
         "expected": ["ADA_DIA_004"], "topic": "CVD risk"},
        {"query": "What are the symptoms and risk factors for developing type 2 diabetes?",
         "expected": ["CDC_DIA_001", "WHO_DIA_001"], "topic": "Symptoms & risk factors"},
        {"query": "What does the A1C test measure and how is it used to monitor diabetes?",
         "expected": ["CDC_DIA_002"], "topic": "A1C monitoring"},
        {"query": "What is the role of insulin resistance and beta cell dysfunction in type 2 diabetes pathophysiology?",
         "expected": ["MDPI_DIA_001"], "topic": "Pathophysiology"},
        {"query": "What are the main complications of type 2 diabetes including retinopathy, nephropathy and neuropathy?",
         "expected": ["MDPI_DIA_002"], "topic": "Complications"},
    ],
    "hypertension": [
        {"query": "What blood pressure targets does the WHO recommend for adults with hypertension?",
         "expected": ["WHO_HTN_001"], "topic": "WHO BP targets"},
        {"query": "What are the 2023 European Society of Hypertension guidelines for blood pressure management?",
         "expected": ["ESH_HTN_001"], "topic": "ESH 2023"},
        {"query": "How does NICE recommend diagnosing hypertension using ambulatory blood pressure monitoring?",
         "expected": ["NICE_HTN_001"], "topic": "NICE ABPM"},
        {"query": "What blood pressure threshold requires treatment according to AHA and ACC guidelines?",
         "expected": ["AHA_HTN_002"], "topic": "AHA/ACC thresholds"},
        {"query": "What lifestyle modifications are recommended to lower blood pressure?",
         "expected": ["AHA_HTN_002", "WHO_HTN_001", "NICE_HTN_001"], "topic": "Lifestyle"},
        {"query": "What is the role of the renin-angiotensin-aldosterone system in the pathophysiology of hypertension?",
         "expected": ["MDPI_HTN_001"], "topic": "RAAS pathophysiology"},
        {"query": "What is the mosaic theory of hypertension and what biological mechanisms does it involve?",
         "expected": ["AHA_HTN_001"], "topic": "Mosaic theory"},
        {"query": "How should resistant hypertension be managed when blood pressure remains uncontrolled on multiple medications?",
         "expected": ["ESH_HTN_001", "AHA_HTN_002"], "topic": "Resistant HTN"},
    ],
    "cholesterol": [
        {"query": "What LDL cholesterol targets does the AHA/ACC guideline recommend for high-risk patients?",
         "expected": ["AHAACC_CHOL_001"], "topic": "AHA/ACC LDL targets"},
        {"query": "What are the ESC/EAS recommended LDL targets for very high cardiovascular risk patients?",
         "expected": ["ESC_CHOL_001"], "topic": "ESC/EAS LDL targets"},
        {"query": "When should PCSK9 inhibitors or ezetimibe be used as nonstatin therapy for LDL lowering?",
         "expected": ["ACC_CHOL_001"], "topic": "Nonstatin therapies"},
        {"query": "How does NICE recommend assessing cardiovascular disease risk before starting statins?",
         "expected": ["NICE_CHOL_001"], "topic": "NICE CVD risk"},
        {"query": "How is familial hypercholesterolemia diagnosed and managed including cascade testing?",
         "expected": ["NICE_CHOL_002"], "topic": "Familial hypercholesterolemia"},
        {"query": "What dietary and lifestyle interventions are recommended to manage dyslipidemia?",
         "expected": ["MDPI_CHOL_001"], "topic": "Lifestyle for dyslipidemia"},
        {"query": "How should hypertriglyceridemia be managed to reduce ASCVD risk?",
         "expected": ["ACC_CHOL_002"], "topic": "Hypertriglyceridemia"},
        {"query": "What is the global burden of high LDL cholesterol and what policies does the World Heart Federation recommend?",
         "expected": ["WHF_CHOL_001"], "topic": "Global policy"},
    ],
}

# ─────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────

def recall_at_k(retrieved, expected_ids, k):
    top_k = {r["source_id"] for r in retrieved[:k]}
    return 1.0 if any(eid in top_k for eid in expected_ids) else 0.0

def reciprocal_rank(retrieved, expected_ids):
    for rank, r in enumerate(retrieved, start=1):
        if r["source_id"] in expected_ids:
            return 1.0 / rank
    return 0.0

def evaluate_domain(index, meta_rows, questions, embedding_client, deployment, top_k=5):
    per_q = []
    for q in questions:
        resp = embedding_client.embeddings.create(input=[q["query"]], model=deployment)
        qv = np.array([resp.data[0].embedding], dtype="float32")
        norms = np.linalg.norm(qv, axis=1, keepdims=True)
        qv = qv / (norms + 1e-9)

        scores, ids = index.search(qv, top_k)
        retrieved = []
        for score, idx in zip(scores[0], ids[0]):
            if 0 <= idx < len(meta_rows):
                retrieved.append({"source_id": meta_rows[idx].get("source_id", ""), "score": float(score)})

        per_q.append({
            "topic":      q["topic"],
            "recall_at_1": recall_at_k(retrieved, q["expected"], 1),
            "recall_at_3": recall_at_k(retrieved, q["expected"], 3),
            "hit_rate":    recall_at_k(retrieved, q["expected"], 5),
            "rr":          reciprocal_rank(retrieved, q["expected"]),
        })

    n = len(per_q)
    return {
        "recall_at_1": round(sum(r["recall_at_1"] for r in per_q) / n, 4),
        "recall_at_3": round(sum(r["recall_at_3"] for r in per_q) / n, 4),
        "hit_rate":    round(sum(r["hit_rate"]    for r in per_q) / n, 4),
        "mrr":         round(sum(r["rr"]          for r in per_q) / n, 4),
    }

# ─────────────────────────────────────────────────────────
# INDEX BUILDING
# ─────────────────────────────────────────────────────────

def build_index(domain, chunk_size, overlap, embedding_client, deployment):
    pdf_paths = sorted((DATA_ROOT / domain).rglob("*.pdf"))
    pdf_paths = [p for p in pdf_paths if not is_excluded(p)]

    all_texts, meta_rows = [], []
    for pdf in pdf_paths:
        source_id = pdf.stem
        pages = read_pdf_pages(pdf)
        para_stream = [{"page": pn, "text": para}
                       for pn, pt in pages
                       for para in split_into_paragraphs(pt)]
        chunks = chunk_paragraph_stream(para_stream, chunk_size=chunk_size, overlap=overlap)
        for i, ch in enumerate(chunks):
            all_texts.append(ch["text"])
            meta_rows.append({"source_id": source_id, "chunk_id": i})

    print(f"    {domain}: {len(all_texts)} chunks → embedding...")
    vecs = embed_with_azure(all_texts, embedding_client, deployment)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / (norms + 1e-9)

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index, meta_rows, len(all_texts)

# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

def main():
    embedding_client = AzureOpenAI(
        api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
        azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT"),
        api_version=os.getenv("AZURE_EMBEDDING_API_VERSION"),
    )
    deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")

    domains = ["diabetes", "hypertension", "cholesterol"]
    all_results = {}

    print("=" * 65)
    print("CHUNK SIZE EXPERIMENT — All 3 Domains")
    print("=" * 65)

    for chunk_size, overlap in CHUNK_SIZES:
        label = f"{chunk_size}chars"
        print(f"\n{'─'*55}")
        print(f"Chunk size = {chunk_size}, overlap = {overlap}")

        domain_metrics = {}
        total_chunks = 0

        for domain in domains:
            index, meta_rows, n = build_index(domain, chunk_size, overlap, embedding_client, deployment)
            total_chunks += n
            metrics = evaluate_domain(index, meta_rows, TEST_QUESTIONS[domain], embedding_client, deployment)
            domain_metrics[domain] = metrics
            print(f"    ✓ {domain}: Hit={metrics['hit_rate']:.1%}  MRR={metrics['mrr']:.3f}")
            time.sleep(0.5)

        # Overall average
        overall = {
            "recall_at_1": round(sum(domain_metrics[d]["recall_at_1"] for d in domains) / 3, 4),
            "recall_at_3": round(sum(domain_metrics[d]["recall_at_3"] for d in domains) / 3, 4),
            "hit_rate":    round(sum(domain_metrics[d]["hit_rate"]    for d in domains) / 3, 4),
            "mrr":         round(sum(domain_metrics[d]["mrr"]         for d in domains) / 3, 4),
        }

        all_results[label] = {
            "chunk_size": chunk_size,
            "overlap":    overlap,
            "total_chunks": total_chunks,
            "by_domain":  domain_metrics,
            "overall":    overall,
        }
        print(f"  → OVERALL: Hit={overall['hit_rate']:.1%}  MRR={overall['mrr']:.3f}  Chunks={total_chunks}")

    # ── Summary table ──
    print("\n" + "=" * 75)
    print("RESULTS SUMMARY")
    print(f"{'Size':<10} {'Chunks':<8} {'Dia Hit':<10} {'HTN Hit':<10} {'Chol Hit':<11} {'Overall Hit':<13} {'MRR'}")
    print("─" * 75)
    for label, r in all_results.items():
        marker = " ←" if r["chunk_size"] == 1000 else ""
        bd = r["by_domain"]
        print(f"{label:<10} {r['total_chunks']:<8} "
              f"{bd['diabetes']['hit_rate']:<10.1%}"
              f"{bd['hypertension']['hit_rate']:<10.1%}"
              f"{bd['cholesterol']['hit_rate']:<11.1%}"
              f"{r['overall']['hit_rate']:<13.1%}"
              f"{r['overall']['mrr']:.3f}{marker}")
    print("=" * 75)

    # Save
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_FILE.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved: {RESULTS_FILE}")

    # Plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = list(all_results.keys())
        x = range(len(labels))
        width = 0.2
        colors = {"diabetes": "#4C72B0", "hypertension": "#DD8452", "cholesterol": "#55A868", "overall": "#C44E52"}

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Hit Rate chart
        ax = axes[0]
        for i, domain in enumerate(domains + ["overall"]):
            vals = [all_results[l]["by_domain"].get(domain, all_results[l]["overall"])["hit_rate"] * 100
                    if domain != "overall" else all_results[l]["overall"]["hit_rate"] * 100
                    for l in labels]
            offset = (i - 1.5) * width
            bars = ax.bar([xi + offset for xi in x], vals, width, label=domain.capitalize(), color=colors[domain])
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"{all_results[l]['chunk_size']}c" for l in labels])
        ax.set_ylabel("Hit Rate@5 (%)")
        ax.set_title("Hit Rate by Chunk Size & Domain")
        ax.set_ylim(0, 110)
        ax.legend()

        # MRR chart
        ax = axes[1]
        for i, domain in enumerate(domains + ["overall"]):
            vals = [all_results[l]["by_domain"].get(domain, all_results[l]["overall"])["mrr"] * 100
                    if domain != "overall" else all_results[l]["overall"]["mrr"] * 100
                    for l in labels]
            offset = (i - 1.5) * width
            ax.bar([xi + offset for xi in x], vals, width, label=domain.capitalize(), color=colors[domain])
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"{all_results[l]['chunk_size']}c" for l in labels])
        ax.set_ylabel("MRR × 100")
        ax.set_title("MRR by Chunk Size & Domain")
        ax.set_ylim(0, 110)
        ax.legend()

        plt.suptitle("Chunk Size Experiment — SynergisticAI (3 Domains, 24 Questions)", fontsize=13)
        plt.tight_layout()
        plt.savefig(CHART_FILE, dpi=150)
        print(f"Chart saved: {CHART_FILE}")
    except ImportError:
        print("matplotlib not available — skipping chart")


if __name__ == "__main__":
    main()
