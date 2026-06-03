import os
import sys
import json
import time
from pathlib import Path
from typing import List, Dict

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import faiss
from openai import AzureOpenAI
from dotenv import load_dotenv

# Import sentence-transformers
from sentence_transformers import CrossEncoder

# Add src to path to allow importing tests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests.evaluate_retrieval import TEST_QUESTIONS, load_index, embed_query, retrieve_top_k, recall_at_k, reciprocal_rank

RESULTS_FILE = Path(__file__).resolve().parent / "eval_reranker_results.json"

def run_evaluation():
    load_dotenv()
    
    # 1. Initialize Azure OpenAI for initial FAISS retrieval
    client = AzureOpenAI(
        api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
        azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT"),
        api_version=os.getenv("AZURE_EMBEDDING_API_VERSION"),
    )
    deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
    if not deployment:
        raise ValueError("Missing AZURE_EMBEDDING_DEPLOYMENT in .env")
    
    # 2. Initialize Cross-Encoder model
    print("Loading State-of-the-Art CrossEncoder model (BAAI/bge-reranker-large)...")
    print("This is a 2.2GB scientific model, it may take a moment to download.")
    # Silence warnings
    import warnings
    warnings.filterwarnings("ignore")
    # Load model
    model = CrossEncoder('BAAI/bge-reranker-large', max_length=512)
    print("Model loaded.\n")

    index_cache: Dict[str, tuple] = {}
    all_results = []

    print("=================================================================")
    print("  RAG RETRIEVAL EVALUATION — FAISS + BERT RE-RANKING")
    print("=================================================================")

    for i, q in enumerate(TEST_QUESTIONS, start=1):
        domain = q["domain"]
        index_type = q["index_type"]
        cache_key = f"{domain}/{index_type}"
        
        if cache_key not in index_cache:
            index_cache[cache_key] = load_index(domain, index_type)
        
        index, meta_rows = index_cache[cache_key]

        # First pass: Retrieve Top-10 using FAISS
        top_10 = retrieve_top_k(q["query"], index, meta_rows, client, deployment, k=10)
        
        # Second pass: Re-rank using CrossEncoder
        # meta_rows has 'text'
        pairs = [[q["query"], chunk["text"]] for chunk in top_10]
        
        # Predict scores
        scores = model.predict(pairs)
        
        # Assign scores and sort descending
        for j, score in enumerate(scores):
            top_10[j]["_cross_score"] = float(score)
            
        reranked = sorted(top_10, key=lambda x: x["_cross_score"], reverse=True)
        
        # Re-assign ranks 1..10
        for rank, chunk in enumerate(reranked, start=1):
            chunk["_rank"] = rank
            
        # We evaluate on the new Top 5
        top_5 = reranked[:5]
        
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
            "query": q["query"],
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
