import re
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

# --- COPY OF VALIDATION LOGIC FROM src/ask_rag.py ---

def extract_citations(text: str):
    """
    Extract inline citations from LLM response.
    Pattern: (ORG, YEAR) like (ADA, 2026), (WHO, 2024)
    """
    # Match patterns like (ADA, 2026), (AHA/ACC, 2018), or (MARS_MED, 2025)
    pattern = r'\(([A-Z][A-Z/_]+),\s*(\d{4})\)'
    matches = re.findall(pattern, text)
    return matches

def validate_citations(llm_response: str, retrieved_chunks: list):
    """
    Validate that citations in LLM response match retrieved chunks.
    """
    extracted = extract_citations(llm_response)
    
    # Get unique orgs from retrieved chunks
    retrieved_orgs = set()
    for chunk in retrieved_chunks:
        org = chunk.get("org", "").strip()
        if org:
            retrieved_orgs.add(org.upper())
    
    valid = []
    hallucinated = []
    
    for org, year in extracted:
        if org.upper() in retrieved_orgs:
            valid.append((org, year))
        else:
            hallucinated.append((org, year))
            
    return {
        'total': len(extracted),
        'valid': len(valid),
        'hallucinated': len(hallucinated),
        'hallucinated_list': hallucinated,
        'accuracy': len(valid) / len(extracted) if extracted else 1.0
    }

# --- DEMONSTRATION ---

print("="*60)
print("DEMO: HALLUCINATION DETECTION SYSTEM")
print("="*60)

# 0. Show the user question
user_question = "What is the HbA1c target for a patient with type 2 diabetes?"
print(f"\n[USER QUESTION]: {user_question}")

# 1. Simulate Retrieved Sources (What the system actually found)
print("\n[1] RETRIEVED SOURCES (Real Context):")
retrieved_chunks = [
    {"org": "ADA", "year": "2026", "text": "HbA1c target is <7%."},
    {"org": "WHO", "year": "2024", "text": "Metformin is first-line."}
]
for i, chunk in enumerate(retrieved_chunks, 1):
    print(f"   {i}. {chunk['org']} ({chunk['year']})")

# 2. Simulate LLM Response (With a fake citation!)
print("\n[2] LLM RESPONSE (With Hallucination):")
llm_response = """
According to the ADA guidelines (ADA, 2026), the target HbA1c is <7%.
However, a recent study by the Mars Medical Board (MARS_MED, 2025) suggests 
that chocolate cures diabetes.
"""
print(llm_response.strip())

# 3. Run Validation
print("\n[3] RUNNING VALIDATION...")
results = validate_citations(llm_response, retrieved_chunks)

# 4. Show Output
print("\n" + "-"*30)
print("VALIDATION RESULTS")
print("-"*30)
print(f"Total citations found: {results['total']}")
print(f"Valid citations:       {results['valid']}")
print(f"Hallucinated:          {results['hallucinated']}")
print(f"Accuracy Score:        {results['accuracy']*100:.1f}%")

if results['hallucinated_list']:
    print("\n[WARNING] HALLUCINATED CITATIONS DETECTED!")
    for org, year in results['hallucinated_list']:
        print(f"   [x] ({org}, {year}) - NOT FOUND in retrieved sources!")
else:
    print("\n[OK] All citations are valid.")

print("="*60)
