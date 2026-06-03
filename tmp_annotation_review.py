import json
import faiss
import os
import numpy as np
from pathlib import Path
from openai import AzureOpenAI
from dotenv import load_dotenv

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests.evaluate_retrieval import TEST_QUESTIONS, load_index, embed_query

def main():
    load_dotenv()
    client = AzureOpenAI(
        api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
        azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT"),
        api_version=os.getenv("AZURE_EMBEDDING_API_VERSION"),
    )
    deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
    
    # We want to re-run the queries that failed in FAISS (eval_results.json)
    with open('tests/eval_results.json', 'r', encoding='utf-8') as f:
        eval_data = json.load(f)
        
    print("\n" + "="*80)
    print("  FULL ANNOTATION REFINEMENT REVIEW")
    print("  Testing top retrieved chunks for validity across all domains")
    print("="*80 + "\n")
    
    for domain in ["diabetes", "hypertension"]:
        print(f"--- {domain.upper()} ---")
        index, meta_rows = load_index(domain, "guidelines")
        failed_qs = [q for q in eval_data['per_question'] if q['domain'] == domain and q['recall_at_1'] == 0.0]
        
        for fail in failed_qs:
            qid = fail['question_id']
            query = fail['query']
            expected = fail['expected_source_ids']
            
            # We re-retrieve the top 1 to actually print its text
            qv = embed_query(query, client, deployment)
            scores, ids = index.search(qv, 1)
            
            chunk = dict(meta_rows[ids[0][0]])
            
            print(f"QUESTION {qid:02d}: {fail['topic']}")
            print(f"  Q: {query}")
            print(f"  Expected: {expected}")
            print(f"\n  [RETRIEVED #1] Source ID: {chunk['source_id']}")
            print(f"  [TEXT] {chunk['text'].strip()[:800]}...")
            print("-" * 80 + "\n")

if __name__ == "__main__":
    main()
