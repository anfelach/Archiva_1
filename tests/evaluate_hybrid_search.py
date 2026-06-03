import os
import sys
import json
from pathlib import Path
from typing import List, Dict

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import faiss
from openai import AzureOpenAI
from dotenv import load_dotenv

# BM25 for Hybrid Search
from rank_bm25 import BM25Okapi

# Add src to path to allow importing tests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests.evaluate_retrieval import TEST_QUESTIONS, load_index, embed_query, recall_at_k, reciprocal_rank

RESULTS_FILE = Path(__file__).resolve().parent / "eval_hybrid_results.json"

RRF_K = 60

def run_evaluation():
    load_dotenv()
    
    # 1. Initialize Azure OpenAI for FAISS retrieval
    client = AzureOpenAI(
        api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
        azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT"),
        api_version=os.getenv("AZURE_EMBEDDING_API_VERSION"),
    )
    deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
    if not deployment:
        raise ValueError("Missing AZURE_EMBEDDING_DEPLOYMENT in .env")

    index_cache: Dict[str, tuple] = {}
    
    # Cache for BM25 models
    bm25_cache = {}

    all_results = []

    print("=================================================================")
    print("  RAG RETRIEVAL EVALUATION — HYBRID (FAISS + BM25 RRF)")
    print("=================================================================")

    for i, q in enumerate(TEST_QUESTIONS, start=1):
        domain = q["domain"]
        index_type = q["index_type"]
        cache_key = f"{domain}/{index_type}"
        
        # Load FAISS and Metadata
        if cache_key not in index_cache:
            index_cache[cache_key] = load_index(domain, index_type)
        
        index, meta_rows = index_cache[cache_key]

        # Build BM25 index on the fly if not cached
        if cache_key not in bm25_cache:
            tokenized_corpus = [chunk["text"].lower().split() for chunk in meta_rows]
            bm25_cache[cache_key] = BM25Okapi(tokenized_corpus)
            
        bm25_model = bm25_cache[cache_key]

        query = q["query"]

        # --- 1. FAISS RETRIEVAL (Top 60) ---
        qv = embed_query(query, client, deployment)
        faiss_scores, faiss_ids = index.search(qv, 60)
        
        faiss_ranks = {}
        for rank, idx in enumerate(faiss_ids[0], start=1):
            if idx != -1:
                faiss_ranks[idx] = rank

        # --- 2. BM25 RETRIEVAL (Top 60) ---
        tokenized_query = query.lower().split()
        bm25_doc_scores = bm25_model.get_scores(tokenized_query)
        
        # Get top 60 indices for BM25
        top_bm25_indices = np.argsort(bm25_doc_scores)[::-1][:60]
        
        bm25_ranks = {}
        for rank, idx in enumerate(top_bm25_indices, start=1):
            if bm25_doc_scores[idx] > 0: # Only count if it actually matched keywords
                bm25_ranks[idx] = rank

        # --- 3. RECIPROCAL RANK FUSION (RRF) ---
        # Get all unique chunk indices retrieved by either method
        all_retrieved_indices = set(faiss_ranks.keys()).union(set(bm25_ranks.keys()))
        
        rrf_scored_results = []
        for idx in all_retrieved_indices:
            f_rank = faiss_ranks.get(idx, 1000) # Penalty if not in top 60
            b_rank = bm25_ranks.get(idx, 1000)  # Penalty if not in top 60
            
            rrf_score = (1.0 / (RRF_K + f_rank)) + (1.0 / (RRF_K + b_rank))
            
            chunk = dict(meta_rows[idx])
            chunk["_rrf_score"] = rrf_score
            rrf_scored_results.append(chunk)

        # Sort combined results by RRF score descending
        rrf_scored_results.sort(key=lambda x: x["_rrf_score"], reverse=True)
        
        # Assign formal ranks
        for rank, chunk in enumerate(rrf_scored_results, start=1):
            chunk["_rank"] = rank
            
        # We evaluate on the new Top 5
        top_5 = rrf_scored_results[:5]
        
        expected = q["expected_source_ids"]
        r1 = recall_at_k(top_5, expected, 1)
        r3 = recall_at_k(top_5, expected, 3)
        r5 = recall_at_k(top_5, expected, 5) # Hit rate
        rr = reciprocal_rank(top_5, expected)
        hit = (r5 > 0.0)

        # Print quick feedback
        mark_hit = "✓" if hit else "✗"
        mark_r1 = "★" if r1 > 0.0 else " "
        print(f"  Q{i:02d} [{mark_hit}{mark_r1}] [{domain[:4].upper()}] {q['topic']}")
        
        all_results.append({
            "question_id": i,
            "domain": domain,
            "topic": q["topic"],
            "query": query,
            "expected_source_ids": expected,
            "top5_retrieved": [c["source_id"] for c in top_5],
            "hit": hit,
            "recall_at_1": r1,
            "recall_at_3": r3,
            "recall_at_5": r5,
            "reciprocal_rank": rr
        })

    # Compile metrics
    domains = ["diabetes", "hypertension", "cholesterol"]
    by_domain = {}

    print("\n=================================================================")
    print("  RESULTS BY DOMAIN")
    print("=================================================================")

    for d in domains:
        d_res = [r for r in all_results if r["domain"] == d]
        if not d_res:
            continue
        by_domain[d] = {
            "n": len(d_res),
            "recall_at_1": float(np.mean([r["recall_at_1"] for r in d_res])),
            "recall_at_3": float(np.mean([r["recall_at_3"] for r in d_res])),
            "recall_at_5": float(np.mean([r["recall_at_5"] for r in d_res])),
            "mrr": float(np.mean([r["reciprocal_rank"] for r in d_res])),
            "hit_rate": float(np.mean([1.0 if r["hit"] else 0.0 for r in d_res])),
        }
        print(f"\n  [{d.upper()}]  ({len(d_res)} questions)")
        print(f"    Recall@1  : {by_domain[d]['recall_at_1']*100:5.1f}%")
        print(f"    Recall@3  : {by_domain[d]['recall_at_3']*100:5.1f}%")
        print(f"    Recall@5  : {by_domain[d]['recall_at_5']*100:5.1f}%")
        print(f"    MRR       : {by_domain[d]['mrr']:.3f}")
        print(f"    Hit Rate  : {by_domain[d]['hit_rate']*100:5.1f}%")

    overall = {
        "recall_at_1": float(np.mean([r["recall_at_1"] for r in all_results])),
        "recall_at_3": float(np.mean([r["recall_at_3"] for r in all_results])),
        "recall_at_5": float(np.mean([r["recall_at_5"] for r in all_results])),
        "mrr": float(np.mean([r["reciprocal_rank"] for r in all_results])),
        "hit_rate": float(np.mean([1.0 if r["hit"] else 0.0 for r in all_results])),
    }
    print("\n=================================================================")
    print("  OVERALL  (60 questions across all domains)")
    print("=================================================================")
    print(f"    Recall@1  : {overall['recall_at_1']*100:5.1f}%")
    print(f"    Recall@3  : {overall['recall_at_3']*100:5.1f}%")
    print(f"    Recall@5  : {overall['recall_at_5']*100:5.1f}%")
    print(f"    MRR       : {overall['mrr']:.3f}")
    print(f"    Hit Rate  : {overall['hit_rate']*100:5.1f}%")
    print("=================================================================\n")

    out_data = {
        "overall": overall,
        "by_domain": by_domain,
        "per_question": all_results
    }
    with RESULTS_FILE.open("w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    print(f"  Results saved to: {RESULTS_FILE}")

if __name__ == "__main__":
    run_evaluation()
