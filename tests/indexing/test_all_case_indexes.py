# tests/test_all_case_indexes.py
"""
Test script to verify all case study indexes work correctly.
Tests diabetes, hypertension, and cholesterol case indexes.
"""
import faiss
import json
import os
from pathlib import Path
from openai import AzureOpenAI
from dotenv import load_dotenv
import numpy as np

# Load environment
load_dotenv()

def test_case_index(domain, query, expected_min_cases=100):
    """Test a single case study index."""
    # Resolve index dir relative to this script (tests/../index)
    index_dir = Path(__file__).resolve().parent.parent / "index" / domain / "cases"
    faiss_path = index_dir / "index.faiss"
    meta_path = index_dir / "meta.jsonl"
    
    print(f"\n{'='*70}")
    print(f"Testing {domain.upper()} Cases Index")
    print(f"{'='*70}")
    print(f"Query: '{query}'")
    print(f"-" * 70)
    
    # Load index
    index = faiss.read_index(str(faiss_path))
    with open(meta_path) as f:
        meta_rows = [json.loads(line) for line in f]
    
    print(f"[OK] Loaded {len(meta_rows)} cases from index")
    
    if len(meta_rows) < expected_min_cases:
        print(f"[WARNING] Expected at least {expected_min_cases} cases, got {len(meta_rows)}")
    
    # Get embedding
    client = AzureOpenAI(
        api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
        azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT"),
        api_version=os.getenv("AZURE_EMBEDDING_API_VERSION")
    )
    
    response = client.embeddings.create(
        input=[query],
        model=os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
    )
    query_vec = np.array([response.data[0].embedding], dtype=np.float32)
    
    # Search
    scores, ids = index.search(query_vec, k=3)
    
    print(f"\nTop 3 Matching Cases:\n")
    for i, (score, idx) in enumerate(zip(scores[0], ids[0]), 1):
        meta = meta_rows[idx]
        print(f"  {i}. Similarity Score: {score:.4f}")
        print(f"     Case ID: {meta.get('source_id', 'N/A')}")
        print(f"     Category: {meta.get('case_category', meta.get('category', 'N/A'))}")
        
        # Domain-specific details
        if domain == "diabetes":
            age = meta.get('patient_age', 'N/A')
            hba1c = meta.get('hba1c', 'N/A')
            print(f"     Age: {age}, HbA1c: {hba1c:.1f}%" if hba1c != 'N/A' else f"     Age: {age}")
        elif domain == "hypertension":
            age = meta.get('age', 'N/A')
            stress = meta.get('stress_level', 'N/A')
            print(f"     Age: {age}, Stress: {stress}")
        elif domain == "cholesterol":
            age = meta.get('age', 'N/A')
            ldl = meta.get('ldl', 'N/A')
            print(f"     Age: {age}, LDL: {ldl:.0f} mg/dL" if ldl != 'N/A' else f"     Age: {age}")
        print()
    
    print(f"[PASS] {domain.capitalize()} cases index test PASSED")
    return True

def main():
    """Run all case index tests."""
    print("\n" + "="*70)
    print("TESTING ALL CASE STUDY INDEXES")
    print("="*70)
    
    tests_passed = 0
    tests_total = 3
    
    try:
        # Test diabetes cases
        if test_case_index(
            "diabetes",
            "60 year old patient with poorly controlled diabetes and high HbA1c",
            expected_min_cases=500
        ):
            tests_passed += 1
    except Exception as e:
        print(f"[FAIL] Diabetes test FAILED: {e}")
    
    try:
        # Test hypertension cases
        if test_case_index(
            "hypertension",
            "45 year old with high salt intake, stress, and family history of hypertension",
            expected_min_cases=200
        ):
            tests_passed += 1
    except Exception as e:
        print(f"[FAIL] Hypertension test FAILED: {e}")
    
    try:
        # Test cholesterol cases
        if test_case_index(
            "cholesterol",
            "50 year old with high LDL cholesterol and cardiovascular risk factors",
            expected_min_cases=500
        ):
            tests_passed += 1
    except Exception as e:
        print(f"[FAIL] Cholesterol test FAILED: {e}")
    
    # Summary
    print(f"\n{'='*70}")
    print(f"RESULTS: {tests_passed}/{tests_total} tests passed")
    print(f"{'='*70}\n")
    
    if tests_passed == tests_total:
        print("[SUCCESS] ALL CASE INDEXES WORKING CORRECTLY!")
        return 0
    else:
        print(f"[WARNING] {tests_total - tests_passed} test(s) failed")
        return 1

if __name__ == "__main__":
    exit(main())
