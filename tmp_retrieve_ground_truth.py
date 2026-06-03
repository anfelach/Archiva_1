"""
Retrieval script to generate ground truth inputs for RAGAS.
Runs top-3 FAISS retrieval for 48 questions across 3 domains (guidelines only).
Prints Q number, domain, source_id, and top-1 chunk text (first 400 chars).
"""
import os
import sys
import json
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import faiss
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent
INDEX_ROOT = ROOT / "index"

# ── Azure embeddings ──────────────────────────────────────────────────────────
client = AzureOpenAI(
    api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
    azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT"),
    api_version=os.getenv("AZURE_EMBEDDING_API_VERSION"),
)
deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")

# ── Load indexes (guidelines only) ───────────────────────────────────────────
def load_index(domain: str):
    index_dir = INDEX_ROOT / domain / "guidelines"
    idx = faiss.read_index(str(index_dir / "index.faiss"))
    with (index_dir / "meta.jsonl").open("r", encoding="utf-8") as f:
        meta = [json.loads(line) for line in f if line.strip()]
    return idx, meta

def embed(query: str) -> np.ndarray:
    resp = client.embeddings.create(input=[query], model=deployment)
    v = np.array(resp.data[0].embedding, dtype="float32")
    norm = np.linalg.norm(v)
    if norm > 0:
        v /= norm
    return v.reshape(1, -1)

def retrieve(query: str, domain: str, k: int = 3):
    idx, meta = INDEXES[domain]
    qv = embed(query)
    scores, ids = idx.search(qv, k)
    results = []
    for score, i in zip(scores[0], ids[0]):
        if i < 0 or i >= len(meta):
            continue
        row = meta[i]
        results.append({
            "source_id": row.get("source_id") or row.get("chunk_id") or row.get("id") or "unknown",
            "text": row.get("text") or row.get("chunk") or row.get("content") or "",
            "score": float(score),
        })
    return results

# ── Pre-load all 3 indexes ────────────────────────────────────────────────────
print("Loading indexes...")
INDEXES = {
    "diabetes":     load_index("diabetes"),
    "hypertension": load_index("hypertension"),
    "cholesterol":  load_index("cholesterol"),
}
print("Indexes loaded.\n")

# ── Questions ─────────────────────────────────────────────────────────────────
QUESTIONS = [
    # DIABETES (Q1-Q16)
    (1,  "diabetes",     "What HbA1c level confirms a diabetes diagnosis per ADA 2025 guidelines?"),
    (2,  "diabetes",     "What fasting plasma glucose level confirms diabetes on two separate occasions?"),
    (3,  "diabetes",     "What 2-hour OGTT value confirms diabetes mellitus?"),
    (4,  "diabetes",     "What is the recommended first-line pharmacological therapy for type 2 diabetes per ADA?"),
    (5,  "diabetes",     "What lifestyle interventions does ADA recommend for patients with prediabetes?"),
    (6,  "diabetes",     "What HbA1c target is recommended for most non-pregnant adults with type 2 diabetes?"),
    (7,  "diabetes",     "How frequently should HbA1c be tested in patients with well-controlled type 2 diabetes?"),
    (8,  "diabetes",     "What self-monitoring of blood glucose frequency is recommended for insulin-treated diabetes?"),
    (9,  "diabetes",     "What cardiovascular risk factors are associated with type 2 diabetes per ADA guidelines?"),
    (10, "diabetes",     "What HbA1c level is associated with increased risk of diabetes complications?"),
    (11, "diabetes",     "My HbA1c came back as 7.2%. What does this mean?"),
    (12, "diabetes",     "My doctor said my HbA1c is 6.1%. Should I be worried?"),
    (13, "diabetes",     "My HbA1c is 5.3%. Is this healthy?"),
    (14, "diabetes",     "My fasting blood glucose was 132 mg/dL on two separate tests. What does this mean?"),
    (15, "diabetes",     "I was just told I have type 2 diabetes. What lifestyle changes does ADA recommend?"),
    (16, "diabetes",     "My HbA1c is 9.5%. My doctor is very concerned. What do guidelines say about this level?"),
    # HYPERTENSION (Q17-Q32)
    (17, "hypertension", "What blood pressure reading defines Stage 1 hypertension per AHA 2017 guidelines?"),
    (18, "hypertension", "What blood pressure reading defines Stage 2 hypertension per AHA 2017 guidelines?"),
    (19, "hypertension", "What blood pressure level defines a hypertensive crisis requiring immediate attention?"),
    (20, "hypertension", "What medication classes are recommended as first-line treatment for Stage 2 hypertension?"),
    (21, "hypertension", "What lifestyle modifications are recommended for elevated blood pressure per AHA guidelines?"),
    (22, "hypertension", "What blood pressure target is recommended for patients with hypertension and diabetes?"),
    (23, "hypertension", "How often should blood pressure be monitored in patients with Stage 1 hypertension?"),
    (24, "hypertension", "What is the recommended method for confirming a hypertension diagnosis per ESH 2023?"),
    (25, "hypertension", "What cardiovascular risk factors are used to stratify hypertension severity per ESH 2023?"),
    (26, "hypertension", "What blood pressure level is associated with significantly increased stroke risk?"),
    (27, "hypertension", "My blood pressure reading was 145 over 92 mmHg. What does this mean?"),
    (28, "hypertension", "My systolic pressure has been consistently 126 mmHg. Is this normal?"),
    (29, "hypertension", "My BP is 134 over 84. My doctor mentioned Stage 1 hypertension. What should I know?"),
    (30, "hypertension", "My blood pressure reading was 118 over 76. Is this good?"),
    (31, "hypertension", "My home blood pressure monitor showed 185 over 118 and I have a severe headache."),
    (32, "hypertension", "My doctor told me I have Stage 2 hypertension. What does AHA recommend for treatment?"),
    # CHOLESTEROL (Q33-Q48)
    (33, "cholesterol",  "What LDL-C level is classified as very high per ACC/AHA 2018 guidelines?"),
    (34, "cholesterol",  "What LDL-C level is classified as optimal per ACC/AHA guidelines?"),
    (35, "cholesterol",  "What total cholesterol level indicates hypercholesterolaemia per ESC/EAS 2019?"),
    (36, "cholesterol",  "What LDL-C target is recommended for very high cardiovascular risk patients per ESC/EAS?"),
    (37, "cholesterol",  "When is ezetimibe recommended as add-on therapy to statin treatment?"),
    (38, "cholesterol",  "What statin intensity is recommended for patients with atherosclerotic cardiovascular disease?"),
    (39, "cholesterol",  "How frequently should lipid panels be monitored in patients on statin therapy?"),
    (40, "cholesterol",  "What HDL-C level is considered low and associated with increased cardiovascular risk?"),
    (41, "cholesterol",  "What risk factors determine cardiovascular risk category for LDL-C treatment targets per ESC/EAS?"),
    (42, "cholesterol",  "What LDL-C target is recommended for secondary prevention after a cardiovascular event?"),
    (43, "cholesterol",  "My LDL cholesterol came back as 215 mg/dL. Is this concerning?"),
    (44, "cholesterol",  "My LDL is 148 mg/dL. My doctor mentioned borderline high. What does this mean?"),
    (45, "cholesterol",  "My LDL is 92 mg/dL. Is this a healthy level?"),
    (46, "cholesterol",  "My LDL is 165 mg/dL and I had a heart attack two years ago. What do the guidelines say?"),
    (47, "cholesterol",  "What are the lifestyle changes recommended to lower LDL cholesterol per ACC/AHA guidelines?"),
    (48, "cholesterol",  "My HDL cholesterol is 32 mg/dL. My doctor said this is low. What does this mean?"),
]

# ── Run retrieval ─────────────────────────────────────────────────────────────
for qnum, domain, question in QUESTIONS:
    try:
        results = retrieve(question, domain, k=3)
        top = results[0] if results else None
        print(f"Q{qnum} | {domain.upper()} | {question}")
        if top:
            print(f"SOURCE: {top['source_id']}")
            print(f"TOP CHUNK: {top['text'][:400]}")
        else:
            print("SOURCE: [no results]")
            print("TOP CHUNK: [no results]")
    except Exception as e:
        print(f"Q{qnum} | {domain.upper()} | {question}")
        print(f"ERROR: {e}")
    print("---")
