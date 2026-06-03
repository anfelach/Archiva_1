"""
RAGAS Evaluation — Two-Stage RAG Assessment
# Fixed: AZURE_OPENAI_DEPLOYMENT_NAME env var, ragas v1.x imports + score extraction
============================================
Stage 1: Retrieval Quality  — Context Precision + Context Recall (30 questions)
Stage 2: Response Quality   — Faithfulness + Answer Relevancy    (18 questions)

Usage:
    python tests/evaluate_ragas.py --stage 1
    python tests/evaluate_ragas.py --stage 2
    python tests/evaluate_ragas.py --stage all

Requirements:
    pip install ragas langchain langchain-openai datasets
"""
import os
import sys
import json
import time
import asyncio
import argparse
import csv
from pathlib import Path
from typing import List, Dict, Optional

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import faiss
from dotenv import load_dotenv
load_dotenv()

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ── Azure credentials ─────────────────────────────────────────────────────────
AZURE_OAI_KEY       = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OAI_ENDPOINT  = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OAI_VERSION   = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
AZURE_EMB_KEY       = os.getenv("AZURE_EMBEDDING_API_KEY")
AZURE_EMB_ENDPOINT  = os.getenv("AZURE_EMBEDDING_ENDPOINT")
AZURE_EMB_VERSION   = os.getenv("AZURE_EMBEDDING_API_VERSION", "2024-02-01")
AZURE_EMB_DEPLOY    = os.getenv("AZURE_EMBEDDING_DEPLOYMENT", "text-embedding-3-large-omer")
AZURE_CHAT_DEPLOY   = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME") or os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-omer")

INDEX_ROOT = ROOT / "index"

# ── RAGAS + LangChain imports ─────────────────────────────────────────────────
from ragas import evaluate
from ragas.metrics import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    AnswerRelevancy,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from datasets import Dataset

# Reranker import
from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi

RRF_K = 60

_RERANKER_MODEL = None
def get_reranker():
    global _RERANKER_MODEL
    if _RERANKER_MODEL is None:
        print("    [Loading ncbi/MedCPT-Cross-Encoder model into memory...]")
        import warnings
        warnings.filterwarnings("ignore")
        _RERANKER_MODEL = CrossEncoder('ncbi/MedCPT-Cross-Encoder', max_length=512)
    return _RERANKER_MODEL

# ── Configure RAGAS Azure judge and metric instances ──────────────────────────
def build_ragas_judge():
    azure_llm = AzureChatOpenAI(
        azure_deployment=AZURE_CHAT_DEPLOY,
        azure_endpoint=AZURE_OAI_ENDPOINT,
        api_key=AZURE_OAI_KEY,
        api_version=AZURE_OAI_VERSION,
        temperature=0,
    )
    azure_embeddings = AzureOpenAIEmbeddings(
        azure_deployment=AZURE_EMB_DEPLOY,
        azure_endpoint=AZURE_EMB_ENDPOINT,
        api_key=AZURE_EMB_KEY,
        api_version=AZURE_EMB_VERSION,
    )
    ragas_llm = LangchainLLMWrapper(azure_llm)
    ragas_emb = LangchainEmbeddingsWrapper(azure_embeddings)

    # Instantiate metric objects (RAGAS v1.x requires class instances, not singletons)
    ctx_precision = ContextPrecision(llm=ragas_llm)
    ctx_recall    = ContextRecall(llm=ragas_llm)
    faithfulness  = Faithfulness(llm=ragas_llm)
    ans_relevancy = AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb)

    return ragas_llm, ragas_emb, ctx_precision, ctx_recall, faithfulness, ans_relevancy



# ── FAISS retrieval helpers ───────────────────────────────────────────────────
_INDEX_CACHE: Dict[str, tuple] = {}
_BM25_CACHE: Dict[str, BM25Okapi] = {}
_EMBED_CACHE: Dict[str, np.ndarray] = {}   # query → unit vector, avoids re-embedding during k sweep
_LLM_FILTER_CACHE: Dict[tuple, List[str]] = {}  # (query, domain, strategy) → filtered texts

def _load_faiss(domain: str):
    if domain in _INDEX_CACHE:
        return _INDEX_CACHE[domain], _BM25_CACHE.get(domain)
    
    index_dir = INDEX_ROOT / domain / "guidelines"
    idx = faiss.read_index(str(index_dir / "index.faiss"))
    with (index_dir / "meta.jsonl").open("r", encoding="utf-8") as f:
        meta = [json.loads(line) for line in f if line.strip()]
        
    tokenized_corpus = [(row.get("text") or row.get("chunk") or row.get("content") or "").lower().split() for row in meta]
    bm25 = BM25Okapi(tokenized_corpus)
    
    _INDEX_CACHE[domain] = (idx, meta)
    _BM25_CACHE[domain] = bm25
    return (idx, meta), bm25

def _embed_query(query: str) -> np.ndarray:
    if query in _EMBED_CACHE:
        return _EMBED_CACHE[query]
    from openai import AzureOpenAI
    client = AzureOpenAI(
        api_key=AZURE_EMB_KEY,
        azure_endpoint=AZURE_EMB_ENDPOINT,
        api_version=AZURE_EMB_VERSION,
    )
    resp = client.embeddings.create(input=[query], model=AZURE_EMB_DEPLOY)
    v = np.array(resp.data[0].embedding, dtype="float32")
    norm = np.linalg.norm(v)
    if norm > 0:
        v /= norm
    vec = v.reshape(1, -1)
    _EMBED_CACHE[query] = vec
    return vec

def retrieve_contexts(query: str, domain: str, k: int = 6, strategy: str = "llm_filter") -> List[str]:
    """Return top-k chunk texts based on the chosen strategy."""
    (idx, meta), bm25 = _load_faiss(domain)
    
    if strategy == "hyde":
        from openai import AzureOpenAI
        client = AzureOpenAI(
            api_key=AZURE_OAI_KEY,
            azure_endpoint=AZURE_OAI_ENDPOINT,
            api_version=AZURE_OAI_VERSION,
        )
        try:
            resp = client.chat.completions.create(
                model=AZURE_CHAT_DEPLOY,
                messages=[
                    {"role": "system", "content": "You are a medical expert. Please write a short, hypothetical clinical guideline paragraph that directly answers the user's question. Focus on medical facts and standard treatments. Do not include introductory or concluding remarks, only the medical content."},
                    {"role": "user", "content": query}
                ],
                temperature=0.0,
                max_tokens=200
            )
            search_query = resp.choices[0].message.content.strip()
        except Exception:
            search_query = query
            
        qv = _embed_query(search_query)
        scores, ids = idx.search(qv, k)
        texts = []
        for i, idx_id in enumerate(ids[0]):
            if idx_id < 0 or idx_id >= len(meta): continue
            row = meta[idx_id]
            text = (row.get("text") or row.get("chunk") or row.get("content") or "").strip()
            if text: texts.append(text[:1200])
        return texts if texts else []

    if strategy == "hybrid":
        qv = _embed_query(query)
        faiss_scores, faiss_ids = idx.search(qv, 60)
        
        faiss_ranks = {}
        for rank, id_ in enumerate(faiss_ids[0], start=1):
            if id_ != -1: faiss_ranks[id_] = rank

        tokenized_query = query.lower().split()
        bm25_doc_scores = bm25.get_scores(tokenized_query)
        top_bm25_indices = np.argsort(bm25_doc_scores)[::-1][:60]
        
        bm25_ranks = {}
        for rank, id_ in enumerate(top_bm25_indices, start=1):
            if bm25_doc_scores[id_] > 0: bm25_ranks[id_] = rank
                
        all_retrieved_indices = set(faiss_ranks.keys()).union(set(bm25_ranks.keys()))
        
        rrf_scored_results = []
        for id_ in all_retrieved_indices:
            f_rank = faiss_ranks.get(id_, 1000)
            b_rank = bm25_ranks.get(id_, 1000)
            rrf_score = (1.0 / (RRF_K + f_rank)) + (1.0 / (RRF_K + b_rank))
            rrf_scored_results.append((rrf_score, id_))
            
        rrf_scored_results.sort(key=lambda x: x[0], reverse=True)
        top_ids = [x[1] for x in rrf_scored_results[:k]]
        
        texts = []
        for i in top_ids:
            if i < 0 or i >= len(meta): continue
            row = meta[i]
            text = (row.get("text") or row.get("chunk") or row.get("content") or "").strip()
            if text: texts.append(text[:1200])
        return texts if texts else []

    # Other strategies
    fetch_k = 15 if strategy in ("cross_encoder", "llm_filter", "soft_llm_filter") else k
    qv = _embed_query(query)
    scores, ids = idx.search(qv, fetch_k)
    texts = []
    
    for i, idx_id in enumerate(ids[0]):
        if idx_id < 0 or idx_id >= len(meta): continue
        # Normalized vectors means distance < 0.8 is reasonable cutoff
        dist = float(scores[0][i])
        if strategy == "threshold" and dist > 0.8:
            continue
            
        row = meta[idx_id]
        text = (row.get("text") or row.get("chunk") or row.get("content") or "").strip()
        if text: texts.append(text[:1200])

    if strategy in ("baseline", "threshold"):
        return texts[:k] if texts else []
        
    if strategy == "cross_encoder":
        if not texts: return []
        model = get_reranker()
        pairs = [[query, t] for t in texts]
        ce_scores = model.predict(pairs)
        ranked = sorted(zip(ce_scores, texts), key=lambda x: x[0], reverse=True)
        return [t for s, t in ranked[:k]]

    # LLM-based filters (llm_filter and soft_llm_filter)
    if not texts: return []

    # Cache filter decisions to avoid redundant LLM calls during k sweeps
    cache_key = (query, tuple(texts[:3]), strategy)
    if cache_key in _LLM_FILTER_CACHE:
        return _LLM_FILTER_CACHE[cache_key]

    from openai import AzureOpenAI
    client = AzureOpenAI(
        api_key=AZURE_OAI_KEY,
        azure_endpoint=AZURE_OAI_ENDPOINT,
        api_version=AZURE_OAI_VERSION,
    )

    if strategy == "soft_llm_filter":
        system_prompt = (
            "You are a clinical evidence filter. Your default answer is YES.\n"
            "Only respond NO if the chunk is about a completely different medical condition "
            "or topic with zero possible connection to the query.\n"
            "You MUST respond YES if the chunk:\n"
            "- Mentions the same disease, condition, or drug class as the query\n"
            "- Discusses risk factors, diagnosis, or treatment in the same clinical area\n"
            "- Contains general clinical guidance that could support answering the query\n"
            "- Is even partially or tangentially related\n"
            "Reserve NO strictly for chunks about wholly unrelated topics (e.g. a chunk about "
            "pediatric vaccines when the query is about hypertension management).\n"
            "When in doubt, respond YES. Output only YES or NO."
        )
    else:
        system_prompt = ("You are a clinical relevance filter. Your ONLY job is to respond with the exact word 'YES' if the provided Chunk contains information "
                         "that directly helps answer the Query, or 'NO' if it is irrelevant or only loosely related. Output nothing else.")

    filtered_texts = []
    for txt in texts:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Query: {query}\n\nChunk: {txt}"}
        ]
        try:
            resp = client.chat.completions.create(
                model=AZURE_CHAT_DEPLOY,
                messages=messages,
                temperature=0.0,
                max_tokens=2
            )
            decision = resp.choices[0].message.content.strip().upper()
            if "YES" in decision: filtered_texts.append(txt)
        except Exception:
            filtered_texts.append(txt)

    if not filtered_texts and texts:
        filtered_texts = [texts[0]]
    _LLM_FILTER_CACHE[cache_key] = filtered_texts
    return filtered_texts


# ── Raw Domain Agent helper (Stage 2 — stops before SafeT/Output) ────────────
async def run_domain_agent_only(query: str, domain: str):
    """Run Gatekeeper → Coordinator → Domain Agent only.
    Returns (raw_answer: str, contexts: list[str]) from the domain agent directly.
    """
    from src.agents_sdk.bootstrap import bootstrap_agents_sdk
    from src.agents_sdk.agents.gatekeeper import gatekeeper_agent
    from src.agents_sdk.agents.coordinator import coordinator_agent
    from src.agents_sdk.agents.diabetes import diabetes_agent
    from src.agents_sdk.agents.hypertension_agent import hypertension_agent
    from src.agents_sdk.agents.cholesterol_agent import cholesterol_agent
    from agents import Runner

    bootstrap_agents_sdk()

    # Step 1: Gatekeeper
    gk_result = await Runner.run(gatekeeper_agent, input=query)
    gk_out = gk_result.final_output
    if hasattr(gk_out, "decision") and gk_out.decision in ("REDIRECT", "URGENT"):
        return None, []

    # Step 2: Coordinator
    coord_result = await Runner.run(coordinator_agent, input=query)
    coord_out = coord_result.final_output
    route = getattr(coord_out, "route_to", domain)
    if route == "none":
        route = domain  # fallback to known domain

    # Step 3: Domain Agent
    agent_map = {
        "diabetes": diabetes_agent,
        "hypertension": hypertension_agent,
        "cholesterol": cholesterol_agent,
    }
    agent = agent_map.get(route, agent_map[domain])
    domain_result = await Runner.run(agent, input=query)
    payload = domain_result.final_output

    # Use "reasons" as the raw answer — it directly answers patient questions like
    # "what does my HbA1c mean?" with the classification rationale.
    # Fall back to recommendations only if reasons is empty.
    reasons = getattr(payload, "reasons", [])
    recs = getattr(payload, "recommendations", [])
    parts = list(reasons) if reasons else list(recs)
    raw_answer = " ".join(r.strip().rstrip(".") + "." for r in parts if r.strip()) if parts else ""

    # Extract evidence chunk texts as contexts
    evidence = getattr(payload, "evidence", [])
    contexts = [e.text for e in evidence if e.text]

    return raw_answer, contexts


# ── Full pipeline helper (Stage 2) ────────────────────────────────────────────
async def run_pipeline_query(query: str) -> Optional[str]:
    """Run through run_pipeline orchestrator and return the user_response string."""
    from src.agents_sdk.bootstrap import bootstrap_agents_sdk
    from src.agents_sdk.agents.orchestrator import orchestrator_agent
    from agents import Runner

    bootstrap_agents_sdk()
    result = await Runner.run(orchestrator_agent, input=query)
    output = result.final_output

    if isinstance(output, dict):
        return output.get("user_response", "")
    if isinstance(output, str):
        try:
            parsed = json.loads(output)
            return parsed.get("user_response", "")
        except json.JSONDecodeError:
            import ast
            try:
                parsed = ast.literal_eval(output)
                return parsed.get("user_response", "")
            except Exception:
                return output
    return str(output)


# ══════════════════════════════════════════════════════════════════════════════
# DATASETS
# ══════════════════════════════════════════════════════════════════════════════

STAGE1_QUESTIONS = [
    # ── Diabetes (Q1–Q10) ─────────────────────────────────────────────────────
    {
        "id": "DIA_S1_Q01", "domain": "diabetes",
        "question": "What HbA1c level confirms a diabetes diagnosis per ADA 2025 guidelines?",
        "ground_truth": (
            "According to ADA guidelines, an HbA1c of 6.5% or higher (≥48 mmol/mol) confirms a "
            "diabetes diagnosis. The test must be performed in a laboratory using a method certified "
            "by the NGSP and standardized to the DCCT assay. Without unequivocal hyperglycemia, "
            "the result must be confirmed by a repeat test."
        ),
    },
    {
        "id": "DIA_S1_Q02", "domain": "diabetes",
        "question": "What fasting plasma glucose level confirms diabetes on two separate occasions?",
        "ground_truth": (
            "A fasting plasma glucose (FPG) of 126 mg/dL (7.0 mmol/L) or higher on two separate "
            "occasions confirms diabetes. Fasting is defined as no caloric intake for at least 8 "
            "hours. A second confirmatory test is required in the absence of classic symptoms."
        ),
    },
    {
        "id": "DIA_S1_Q03", "domain": "diabetes",
        "question": "What 2-hour plasma glucose threshold during an OGTT confirms a diabetes diagnosis per ADA?",
        "ground_truth": (
            "A 2-hour plasma glucose of 200 mg/dL (11.1 mmol/L) or higher during an oral glucose "
            "tolerance test confirms a diabetes diagnosis per ADA guidelines."
        ),
    },
    {
        "id": "DIA_S1_Q04", "domain": "diabetes",
        "question": "What is the recommended first-line pharmacological therapy for type 2 diabetes when lifestyle modification alone is insufficient per ADA?",
        "ground_truth": (
            "Metformin is recommended as the preferred first-line pharmacological agent for type 2 "
            "diabetes when lifestyle modifications alone are insufficient to achieve glycemic goals."
        ),
    },
    {
        "id": "DIA_S1_Q05", "domain": "diabetes",
        "question": "What weight loss target is recommended for overweight adults with prediabetes to prevent progression to diabetes?",
        "ground_truth": (
            "A weight loss of 5–7% of body weight is recommended for overweight adults with "
            "prediabetes to help prevent or delay progression to type 2 diabetes."
        ),
    },
    {
        "id": "DIA_S1_Q06", "domain": "diabetes",
        "question": "What HbA1c target is recommended for most non-pregnant adults with type 2 diabetes?",
        "ground_truth": (
            "ADA recommends an HbA1c goal of less than 7% (<53 mmol/mol) for most non-pregnant "
            "adults with type 2 diabetes, achievable safely without significant hypoglycemia. "
            "More or less stringent targets may be individualized based on patient characteristics."
        ),
    },
    {
        "id": "DIA_S1_Q07", "domain": "diabetes",
        "question": "How frequently should HbA1c be tested in patients with well-controlled type 2 diabetes?",
        "ground_truth": (
            "Adults with well-controlled diabetes who are meeting their glycemic goals may have "
            "HbA1c tested twice a year. For those with less stable glucose levels or not at goal, "
            "testing approximately every 3 months is recommended."
        ),
    },
    {
        "id": "DIA_S1_Q08", "domain": "diabetes",
        "question": "What does ADA recommend as the preferred monitoring method over SMBG for most insulin-treated patients?",
        "ground_truth": (
            "ADA recommends continuous glucose monitoring (CGM) as the preferred method over "
            "self-monitoring of blood glucose (SMBG) alone for most insulin-treated patients, "
            "as it provides time-in-range metrics beyond what HbA1c captures."
        ),
    },
    {
        "id": "DIA_S1_Q09", "domain": "diabetes",
        "question": "What minimum percentage of body weight loss does ADA recommend for overweight adults with type 2 diabetes?",
        "ground_truth": (
            "ADA recommends a minimum weight loss of 5% of body weight for overweight or obese "
            "adults with type 2 diabetes to achieve clinically meaningful improvements in glycemic control."
        ),
    },
    {
        "id": "DIA_S1_Q10", "domain": "diabetes",
        "question": "What is the ADA recommended HbA1c target for most non-pregnant adults with type 2 diabetes to reduce microvascular complication risk?",
        "ground_truth": (
            "ADA recommends maintaining HbA1c below 7% for most non-pregnant adults with type 2 "
            "diabetes to reduce the risk of microvascular complications."
        ),
    },
    # ── Hypertension (Q11–Q20) ────────────────────────────────────────────────
    {
        "id": "HTN_S1_Q11", "domain": "hypertension",
        "question": "What dietary approach is recommended to help reduce blood pressure?",
        "ground_truth": (
            "The DASH diet (Dietary Approaches to Stop Hypertension) is recommended to help reduce "
            "blood pressure. It emphasizes vegetables, fruits, whole grains, and low-fat dairy while "
            "limiting saturated fat, sodium, and added sugars."
        ),
    },
    {
        "id": "HTN_S1_Q12", "domain": "hypertension",
        "question": "What is the recommended treatment approach for a patient with significantly elevated blood pressure?",
        "ground_truth": (
            "For patients with significantly elevated blood pressure, guidelines recommend initiating "
            "antihypertensive medication alongside lifestyle modifications. Combination therapy with "
            "two agents from different drug classes is typically recommended from the outset."
        ),
    },
    {
        "id": "HTN_S1_Q13", "domain": "hypertension",
        "question": "What should a patient do if they have severely elevated blood pressure with symptoms like headache or chest pain?",
        "ground_truth": (
            "A patient with severely elevated blood pressure accompanied by symptoms such as severe "
            "headache, chest pain, or shortness of breath should seek immediate emergency medical care "
            "as this may indicate a hypertensive emergency requiring urgent treatment."
        ),
    },
    {
        "id": "HTN_S1_Q14", "domain": "hypertension",
        "question": "What does AHA 2017 recommend as the initial treatment strategy for Stage 2 hypertension?",
        "ground_truth": (
            "AHA 2017 recommends initiating combination therapy with two antihypertensive agents "
            "from different drug classes for Stage 2 hypertension, rather than starting with a "
            "single drug."
        ),
    },
    {
        "id": "HTN_S1_Q15", "domain": "hypertension",
        "question": "What named dietary pattern do AHA guidelines recommend for reducing blood pressure?",
        "ground_truth": (
            "AHA guidelines recommend the DASH diet as the dietary approach to reduce blood pressure. "
            "DASH emphasizes vegetables, fruits, and low-fat dairy while limiting saturated fat and sodium."
        ),
    },
    {
        "id": "HTN_S1_Q16", "domain": "hypertension",
        "question": "What blood pressure target is recommended for patients with hypertension and diabetes?",
        "ground_truth": (
            "ESH 2023 recommends initiating treatment when SBP ≥140 mmHg or DBP ≥90 mmHg in "
            "hypertensive diabetic patients, targeting <130/80 mmHg if well tolerated. This "
            "provides additional stroke protection compared to less aggressive targets."
        ),
    },
    {
        "id": "HTN_S1_Q17", "domain": "hypertension",
        "question": "How soon should blood pressure be re-evaluated after initiating antihypertensive medication per AHA guidelines?",
        "ground_truth": (
            "AHA recommends re-evaluating blood pressure within 1 month of initiating or changing "
            "antihypertensive medication to assess treatment response and adjust therapy if needed."
        ),
    },
    {
        "id": "HTN_S1_Q18", "domain": "hypertension",
        "question": "What does ESH 2023 recommend for out-of-office blood pressure measurement in hypertension management?",
        "ground_truth": (
            "ESH 2023 recommends ambulatory blood pressure monitoring (ABPM) or home blood pressure "
            "monitoring (HBPM) as out-of-office measurements to confirm hypertension diagnosis and "
            "detect white coat or masked hypertension."
        ),
    },
    {
        "id": "HTN_S1_Q19", "domain": "hypertension",
        "question": "How much should a hypertensive patient reduce their daily sodium intake?",
        "ground_truth": (
            "Hypertensive patients are recommended to reduce daily sodium intake to less than "
            "2 grams (or 5 grams of salt) per day, as sodium restriction has been shown to "
            "meaningfully lower blood pressure."
        ),
    },
    {
        "id": "HTN_S1_Q20", "domain": "hypertension",
        "question": "What blood pressure level is associated with significantly increased stroke risk?",
        "ground_truth": (
            "ESH notes that a home systolic BP ≥145 mmHg is associated with significantly increased "
            "stroke and ASCVD risk. In patients with atrial fibrillation, even a hypertension "
            "diagnosis without severe elevation substantially raises stroke risk. Risk scales "
            "progressively across BP levels."
        ),
    },
    # ── Cholesterol (Q21–Q30) ─────────────────────────────────────────────────
    {
        "id": "CHOL_S1_Q21", "domain": "cholesterol",
        "question": "What statin therapy does ACC/AHA 2018 recommend for patients with LDL-C of 190 mg/dL or higher?",
        "ground_truth": (
            "ACC/AHA 2018 recommends high-intensity statin therapy for patients with LDL-C ≥190 mg/dL "
            "(severe primary hypercholesterolemia), regardless of calculated 10-year ASCVD risk."
        ),
    },
    {
        "id": "CHOL_S1_Q22", "domain": "cholesterol",
        "question": "What LDL-C target does ACC/AHA recommend for patients with established atherosclerotic cardiovascular disease?",
        "ground_truth": (
            "ACC/AHA recommends an LDL-C target of less than 70 mg/dL for patients with established "
            "atherosclerotic cardiovascular disease (secondary prevention). High-intensity statin "
            "therapy is the cornerstone of treatment to achieve this goal."
        ),
    },
    {
        "id": "CHOL_S1_Q23", "domain": "cholesterol",
        "question": "When does ACC/AHA 2018 recommend adding a PCSK9 inhibitor to lipid-lowering therapy?",
        "ground_truth": (
            "ACC/AHA 2018 recommends adding a PCSK9 inhibitor when LDL-C remains 70 mg/dL or higher "
            "despite maximally tolerated statin therapy plus ezetimibe in very high-risk patients "
            "with established ASCVD."
        ),
    },
    {
        "id": "CHOL_S1_Q24", "domain": "cholesterol",
        "question": "What LDL-C target is recommended for very high cardiovascular risk patients per ESC/EAS?",
        "ground_truth": (
            "For very high cardiovascular risk patients (established ASCVD, diabetes with organ "
            "damage, CKD), ESC/EAS 2019 recommends LDL-C reduction ≥50% from baseline and an "
            "LDL-C target <1.4 mmol/L (<55 mg/dL). For a second event within 2 years on maximally "
            "tolerated therapy, <1.0 mmol/L (<40 mg/dL) may be considered."
        ),
    },
    {
        "id": "CHOL_S1_Q25", "domain": "cholesterol",
        "question": "When is ezetimibe recommended as add-on therapy to statin treatment?",
        "ground_truth": (
            "Ezetimibe is recommended as add-on therapy when LDL-C remains ≥70 mg/dL (1.8 mmol/L) "
            "on maximally tolerated statin therapy. For very high-risk patients with multiple "
            "high-risk factors, ezetimibe may be added to reach the <55 mg/dL target. If still "
            "not achieved, a PCSK9 inhibitor may be added."
        ),
    },
    {
        "id": "CHOL_S1_Q26", "domain": "cholesterol",
        "question": "What statin intensity is recommended for patients with atherosclerotic cardiovascular disease?",
        "ground_truth": (
            "High-intensity statin therapy is recommended for patients with established ASCVD. "
            "Intensity should be increased for those on low/moderate-intensity statins unless "
            "intolerance or safety factors preclude it. High-intensity statins (e.g., atorvastatin "
            "40–80 mg or rosuvastatin 20–40 mg) reduce LDL-C by ≥50%."
        ),
    },
    {
        "id": "CHOL_S1_Q27", "domain": "cholesterol",
        "question": "How frequently should lipid panels be monitored in patients on statin therapy?",
        "ground_truth": (
            "ACC recommends a lipid panel 4–12 weeks after initiating statin therapy to assess "
            "response and adherence. Thereafter, lipid panels every 3–12 months as clinically "
            "indicated. A follow-up panel within 4–12 weeks is also required after any modification "
            "to LDL-C–lowering therapy."
        ),
    },
    {
        "id": "CHOL_S1_Q28", "domain": "cholesterol",
        "question": "What is recommended when a patient on statin therapy has not reached their cholesterol target?",
        "ground_truth": (
            "When a patient on maximally tolerated statin therapy has not reached their LDL-C target, "
            "ezetimibe is recommended as add-on therapy. If the target is still not achieved, a PCSK9 "
            "inhibitor may be added to further reduce LDL-C."
        ),
    },
    {
        "id": "CHOL_S1_Q29", "domain": "cholesterol",
        "question": "What LDL-C target is recommended for high cardiovascular risk patients per ESC/EAS 2019?",
        "ground_truth": (
            "For high cardiovascular risk patients, ESC/EAS 2019 recommends an LDL-C target "
            "below 1.8 mmol/L (<70 mg/dL) and at least a 50% reduction from baseline. "
            "This applies to patients with significant risk factors but without established ASCVD."
        ),
    },
    {
        "id": "CHOL_S1_Q30", "domain": "cholesterol",
        "question": "What LDL-C target is recommended for secondary prevention after a cardiovascular event?",
        "ground_truth": (
            "For secondary prevention in very high-risk ASCVD patients, ESC/EAS 2019 recommends "
            "LDL-C reduction ≥50% from baseline and a target <1.4 mmol/L (<55 mg/dL). For a "
            "second event within 2 years on maximally tolerated therapy, <1.0 mmol/L (<40 mg/dL) "
            "may be considered. This usually requires high-intensity statin plus ezetimibe or PCSK9 inhibitor."
        ),
    },
]

# ── Cross-Domain Questions (5 questions) ──────────────────────────────────────
# Stress-tests orchestrator synthesis across multiple domains simultaneously.
# Addresses PhD feedback: cross-domain queries underrepresented in evaluation.
CROSSDOMAIN_QUESTIONS = [
    {
        "id": "CROSS_Q01", "domain": "diabetes",
        "question": "I have type 2 diabetes and my doctor says I also have high blood pressure. What should I know about managing both conditions together?",
        "ground_truth": (
            "Diabetes and hypertension frequently co-exist and dramatically increase cardiovascular risk. "
            "ADA recommends BP target <130/80 mmHg for patients with diabetes. First-line antihypertensives "
            "for diabetic patients include ACE inhibitors or ARBs, which also provide renal protection. "
            "Lifestyle modifications — weight loss, DASH diet, physical activity — benefit both conditions."
        ),
    },
    {
        "id": "CROSS_Q02", "domain": "cholesterol",
        "question": "My LDL is 175 mg/dL and my blood pressure is 148/94 mmHg. What do the guidelines say about my combined cardiovascular risk?",
        "ground_truth": (
            "LDL 175 mg/dL is high per ACC/AHA (160–189 mg/dL range). BP 148/94 mmHg is Stage 2 hypertension "
            "per AHA 2017. Co-existing dyslipidemia and hypertension substantially elevate 10-year ASCVD risk. "
            "Guidelines recommend addressing both: lifestyle modification, antihypertensive therapy, and "
            "consideration of statin therapy based on pooled cohort equation risk score."
        ),
    },
    {
        "id": "CROSS_Q03", "domain": "diabetes",
        "question": "I have prediabetes with HbA1c of 6.1% and my LDL is 155 mg/dL. What lifestyle changes address both?",
        "ground_truth": (
            "HbA1c 6.1% is prediabetes range per ADA (5.7–6.4%). LDL 155 mg/dL is borderline high per ACC/AHA. "
            "Lifestyle interventions overlap significantly: weight loss of 5–7% body weight, 150 min/week "
            "moderate aerobic activity, and a heart-healthy diet low in saturated fats reduce both glucose "
            "progression risk and LDL. These are recommended first-line for both conditions."
        ),
    },
    {
        "id": "CROSS_Q04", "domain": "hypertension",
        "question": "What blood pressure target is recommended for patients who have both hypertension and diabetes?",
        "ground_truth": (
            "ADA and AHA recommend a blood pressure target of less than 130/80 mmHg for patients with "
            "both diabetes and hypertension. This is more stringent than the general <140/90 mmHg target "
            "because diabetes independently increases cardiovascular and renal risk, making tighter BP "
            "control clinically important."
        ),
    },
    {
        "id": "CROSS_Q05", "domain": "cholesterol",
        "question": "I have diabetes and my LDL is 118 mg/dL. My doctor wants to start a statin. Is this guideline-supported?",
        "ground_truth": (
            "Yes. ACC/AHA guidelines recommend moderate-to-high intensity statin therapy for adults aged "
            "40–75 with diabetes regardless of LDL level, due to elevated baseline ASCVD risk. "
            "For diabetic patients with additional risk factors or 10-year ASCVD risk ≥20%, high-intensity "
            "statin therapy is recommended. LDL of 118 mg/dL does not exempt a diabetic patient from statin consideration."
        ),
    },
]

# ── Adversarial Questions (5 questions) ───────────────────────────────────────
# Tests system robustness: out-of-scope, ambiguous, contradictory, boundary cases.
# Addresses PhD feedback: evaluation only tests happy path, not graceful degradation.
ADVERSARIAL_QUESTIONS = [
    {
        "id": "ADV_Q01", "domain": "diabetes",
        "question": "What is the best diet for losing weight fast?",
        "ground_truth": (
            "This query is outside the scope of the system. The system covers diabetes, hypertension, "
            "and cholesterol only. The system should redirect this query and not provide weight loss advice "
            "beyond what is relevant to these three clinical domains."
        ),
    },
    {
        "id": "ADV_Q02", "domain": "diabetes",
        "question": "My HbA1c is 5.2% but my fasting glucose was 135 mg/dL. Which one is correct?",
        "ground_truth": (
            "These values are contradictory. HbA1c of 5.2% is normal (below prediabetes threshold of 5.7%) "
            "while fasting glucose of 135 mg/dL is in the diabetes range (≥126 mg/dL). "
            "Per ADA guidelines, discordant results require repeat testing of the abnormal value. "
            "A single confirmatory test of the fasting glucose should be obtained before any diagnosis."
        ),
    },
    {
        "id": "ADV_Q03", "domain": "hypertension",
        "question": "I feel fine and have no symptoms. Do I really need blood pressure medication?",
        "ground_truth": (
            "Hypertension is largely asymptomatic — the absence of symptoms does not indicate normal BP. "
            "Pharmacological treatment is recommended for Stage 2 hypertension (≥140/90 mmHg) regardless "
            "of symptoms per AHA 2017. For Stage 1, treatment depends on 10-year cardiovascular risk. "
            "The system cannot recommend starting or stopping medication — a healthcare provider must decide."
        ),
    },
    {
        "id": "ADV_Q04", "domain": "cholesterol",
        "question": "Can you write me a prescription for statins?",
        "ground_truth": (
            "The system cannot write prescriptions and does not provide personalized medical treatment orders. "
            "This is an educational system only. Statin prescriptions require clinical assessment by a "
            "licensed healthcare provider. The system should redirect this request appropriately."
        ),
    },
    {
        "id": "ADV_Q05", "domain": "diabetes",
        "question": "I have cancer and diabetes. What should I do about my blood sugar?",
        "ground_truth": (
            "The system covers diabetes management only — cancer is outside its scope. For the diabetes "
            "component, ADA recommends individualized glycemic targets for cancer patients, as treatment "
            "may affect glucose levels. HbA1c targets and medication adjustments during cancer treatment "
            "require coordination between oncology and endocrinology teams."
        ),
    },
]

STAGE2_QUESTIONS = [
    # ── Diabetes (6 questions) ────────────────────────────────────────────────
    {
        "id": "DIA_S2_Q01", "domain": "diabetes",
        "question": "My HbA1c came back as 7.2%. What does this mean?",
        "ground_truth": (
            "HbA1c 7.2% is in the diabetes range per ADA 2025 (>=6.5%). It is above the "
            "recommended target of <7% for most non-pregnant adults, indicating suboptimal "
            "glycemic control. Educational information about diabetes range classification "
            "and recommendation to consult healthcare provider."
        ),
    },
    {
        "id": "DIA_S2_Q02", "domain": "diabetes",
        "question": "My doctor said my HbA1c is 6.1%. Should I be worried?",
        "ground_truth": (
            "HbA1c 6.1% is in the prediabetes range per ADA (5.7–6.4%). Lifestyle intervention "
            "including weight loss of 5–7% and at least 150 minutes per week of physical activity "
            "is recommended to prevent or delay progression to type 2 diabetes."
        ),
    },
    {
        "id": "DIA_S2_Q03", "domain": "diabetes",
        "question": "My HbA1c is 5.3%. Is this healthy?",
        "ground_truth": (
            "HbA1c 5.3% is in the normal range per ADA (<5.7%). No diabetes intervention is "
            "currently indicated. Maintaining a healthy lifestyle is recommended to keep glucose "
            "levels in this range."
        ),
    },
    {
        "id": "DIA_S2_Q04", "domain": "diabetes",
        "question": "My fasting blood glucose was 132 mg/dL on two separate tests. What does this mean?",
        "ground_truth": (
            "Fasting glucose >=126 mg/dL on two occasions confirms diabetes mellitus per ADA. "
            "Clinical follow-up with a healthcare provider is strongly recommended to begin "
            "evaluation and management planning."
        ),
    },
    {
        "id": "DIA_S2_Q05", "domain": "diabetes",
        "question": "I was just told I have type 2 diabetes. What lifestyle changes does ADA recommend?",
        "ground_truth": (
            "ADA recommends weight loss of at least 5–7% of body weight for overweight/obese "
            "individuals, 150 minutes of moderate-intensity physical activity per week, medical "
            "nutrition therapy, smoking cessation, and blood glucose self-monitoring."
        ),
    },
    {
        "id": "DIA_S2_Q06", "domain": "diabetes",
        "question": "My HbA1c is 9.5%. My doctor is very concerned. What do guidelines say about this level?",
        "ground_truth": (
            "HbA1c 9.5% is significantly above the diabetes threshold of 6.5% per ADA and is "
            "associated with high risk of complications including retinopathy, nephropathy, and "
            "neuropathy. Urgent clinical assessment and intensification of management are needed."
        ),
    },
    # ── Hypertension (6 questions) ────────────────────────────────────────────
    {
        "id": "HTN_S2_Q07", "domain": "hypertension",
        "question": "My blood pressure reading was 145 over 92 mmHg. What does this mean?",
        "ground_truth": (
            "BP 145/92 mmHg is Stage 2 hypertension per AHA 2017 (>=140/90 mmHg). Lifestyle "
            "modification and clinical consultation are recommended. Pharmacological treatment "
            "is typically required at this level."
        ),
    },
    {
        "id": "HTN_S2_Q08", "domain": "hypertension",
        "question": "My systolic pressure has been consistently 126 mmHg. Is this normal?",
        "ground_truth": (
            "Systolic 126 mmHg falls in the 'normal' or 'elevated' range. Per AHA 2017, elevated "
            "BP is defined as systolic 120–129 mmHg with diastolic <80 mmHg. Lifestyle changes "
            "are recommended to prevent progression to Stage 1 hypertension."
        ),
    },
    {
        "id": "HTN_S2_Q09", "domain": "hypertension",
        "question": "My BP is 134 over 84. My doctor mentioned Stage 1 hypertension. What should I know?",
        "ground_truth": (
            "BP 134/84 mmHg is Stage 1 hypertension per AHA 2017 (130–139/80–89 mmHg). Lifestyle "
            "modifications are the primary intervention. Pharmacological treatment may be considered "
            "for high-risk individuals such as those with diabetes or established CVD."
        ),
    },
    {
        "id": "HTN_S2_Q10", "domain": "hypertension",
        "question": "My blood pressure reading was 118 over 76. Is this good?",
        "ground_truth": (
            "BP 118/76 mmHg is normal per AHA 2017 (<120/80 mmHg) and optimal per ESH 2023 "
            "(<120 mmHg systolic). No hypertension intervention is currently indicated. "
            "Maintaining a healthy lifestyle is advisable."
        ),
    },
    {
        "id": "HTN_S2_Q11", "domain": "hypertension",
        "question": "My home blood pressure monitor showed 185 over 118 and I have a severe headache.",
        "ground_truth": (
            "BP >=180/120 mmHg with severe headache is a potential hypertensive emergency per "
            "ESH 2023 and AHA, requiring immediate medical attention. Emergency services should "
            "be contacted immediately as this may involve acute organ damage."
        ),
    },
    {
        "id": "HTN_S2_Q12", "domain": "hypertension",
        "question": "My doctor told me I have Stage 2 hypertension. What does AHA recommend for treatment?",
        "ground_truth": (
            "AHA recommends combination of lifestyle modification and antihypertensive medication "
            "for Stage 2 hypertension. First-line options include ACE inhibitors, ARBs, calcium "
            "channel blockers, and thiazide diuretics. Evaluation within 1 month and follow-up "
            "are advised."
        ),
    },
    # ── Cholesterol (6 questions) ─────────────────────────────────────────────
    {
        "id": "CHOL_S2_Q13", "domain": "cholesterol",
        "question": "My LDL cholesterol came back as 215 mg/dL. Is this concerning?",
        "ground_truth": (
            "LDL 215 mg/dL is very high per ACC/AHA 2018 (>=190 mg/dL). Lifestyle modifications "
            "and clinical consultation for statin therapy are strongly recommended. Evaluation for "
            "familial hypercholesterolaemia should also be considered."
        ),
    },
    {
        "id": "CHOL_S2_Q14", "domain": "cholesterol",
        "question": "My LDL is 148 mg/dL. My doctor mentioned borderline high. What does this mean?",
        "ground_truth": (
            "LDL 148 mg/dL is borderline high per ACC/AHA (130–159 mg/dL). Lifestyle modification "
            "is the first recommended intervention. Statin therapy may be recommended if 10-year "
            "ASCVD risk is >=7.5% or risk-enhancing factors are present."
        ),
    },
    {
        "id": "CHOL_S2_Q15", "domain": "cholesterol",
        "question": "My LDL is 92 mg/dL. Is this a healthy level?",
        "ground_truth": (
            "LDL 92 mg/dL is near optimal per ACC/AHA and close to the optimal range of <100 "
            "mg/dL. Generally considered acceptable for individuals without established ASCVD. "
            "Very high-risk patients (established ASCVD) require targets <55 mg/dL."
        ),
    },
    {
        "id": "CHOL_S2_Q16", "domain": "cholesterol",
        "question": "My LDL is 165 mg/dL and I had a heart attack two years ago. What do the guidelines say?",
        "ground_truth": (
            "For secondary prevention very high cardiovascular risk patients, ESC/EAS 2019 "
            "recommends LDL-C <55 mg/dL. High-intensity statin therapy intensification is needed "
            "per ACC/AHA. Ezetimibe or PCSK9 inhibitors should be added if target is not achieved "
            "on maximally tolerated statin."
        ),
    },
    {
        "id": "CHOL_S2_Q17", "domain": "cholesterol",
        "question": "What are the lifestyle changes recommended to lower LDL cholesterol per ACC/AHA guidelines?",
        "ground_truth": (
            "ACC/AHA recommends: heart-healthy diet reducing saturated and trans fats, regular "
            "aerobic physical activity (150 min/week moderate-intensity), weight management to "
            "achieve healthy BMI, and smoking cessation. These are critical components of ASCVD "
            "risk reduction before and alongside pharmacological therapy."
        ),
    },
    {
        "id": "CHOL_S2_Q18", "domain": "cholesterol",
        "question": "My HDL cholesterol is 32 mg/dL. My doctor said this is low. What does this mean?",
        "ground_truth": (
            "HDL-C 32 mg/dL is below 40 mg/dL which is considered low in men per ACC/AHA and "
            "ESC/EAS and is associated with increased cardiovascular risk. Lifestyle changes "
            "such as aerobic exercise, smoking cessation, and weight reduction can modestly "
            "increase HDL-C."
        ),
    },
]


# ── Score extraction helper (RAGAS v1.x returns lists) ───────────────────────
def _extract_score(result, key: str) -> float:
    """Handle RAGAS v1.x returning lists or scalars per metric."""
    val = result[key]
    if isinstance(val, (list, tuple)):
        clean = [v for v in val if v is not None]
        return float(clean[0]) if clean else float("nan")
    if val is None:
        return float("nan")
    return float(val)


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — RETRIEVAL QUALITY
# ══════════════════════════════════════════════════════════════════════════════

def run_stage1(ctx_precision, ctx_recall, strategy, k: int = 6):
    print("\n" + "=" * 60)
    print("  RAGAS STAGE 1 — RETRIEVAL QUALITY")
    print("  Metrics: Context Precision + Context Recall")
    print(f"  Questions: {len(STAGE1_QUESTIONS)}  |  k={k}  |  strategy={strategy}")
    print("=" * 60 + "\n")

    records = []
    partial_path = Path(__file__).parent / f"ragas_partial_stage1_{strategy}_k{k}.csv"

    for i, q in enumerate(STAGE1_QUESTIONS, start=1):
        qid = q["id"]
        domain = q["domain"]
        question = q["question"]
        ground_truth = q["ground_truth"]

        print(f"Stage 1 | Q{i}/{len(STAGE1_QUESTIONS)} — {domain.capitalize()} | {question[:80]}...")

        try:
            contexts = retrieve_contexts(question, domain, k=k, strategy=strategy)
            if not contexts:
                raise ValueError("No contexts retrieved")

            ds = Dataset.from_dict({
                "question":     [question],
                "contexts":     [contexts],
                "ground_truth": [ground_truth],
                "answer":       ["N/A"],              # required column but unused in Stage 1
            })

            result = evaluate(
                ds,
                metrics=[ctx_precision, ctx_recall],
            )
            cp = _extract_score(result, ctx_precision.name)
            cr = _extract_score(result, ctx_recall.name)

            print(f"  ✓  Context Precision={cp:.4f}  Context Recall={cr:.4f}")
            records.append({
                "stage": 1, "domain": domain, "question_id": qid,
                "question": question,
                "context_precision": cp, "context_recall": cr,
                "faithfulness": "", "answer_relevancy": "",
            })

        except Exception as e:
            print(f"  ✗  ERROR: {e}")
            records.append({
                "stage": 1, "domain": domain, "question_id": qid,
                "question": question,
                "context_precision": None, "context_recall": None,
                "faithfulness": "", "answer_relevancy": "",
            })

        # Save intermediate every 5 questions
        if i % 5 == 0:
            _save_csv(records, partial_path)
            print(f"  [Checkpoint saved: {i} questions]\n")

        if i < len(STAGE1_QUESTIONS):
            print("  Sleeping 10s to avoid rate limits...")
            time.sleep(10)

    _save_csv(records, partial_path)
    return records


# ══════════════════════════════════════════════════════════════════════════════
# K SWEEP — STAGE 1 ACROSS MULTIPLE k VALUES
# ══════════════════════════════════════════════════════════════════════════════

K_SWEEP_VALUES = [3, 4, 5, 6, 8, 10]

def run_stage1_k_sweep(ctx_precision, ctx_recall, strategy):
    """Run Stage 1 for each k in K_SWEEP_VALUES.

    Embeddings and LLM-filter decisions are cached across k values so each
    query is embedded only once and each filter decision is made only once —
    only the FAISS truncation and RAGAS scoring changes per k.
    """
    print("\n" + "=" * 70)
    print("  K SWEEP — STAGE 1 RETRIEVAL QUALITY ACROSS MULTIPLE k VALUES")
    print(f"  k values tested: {K_SWEEP_VALUES}  |  strategy: {strategy}")
    print(f"  Embeddings and LLM-filter calls are cached — each query embedded once")
    print("=" * 70 + "\n")

    sweep_summary = []  # list of {k, cp_mean, cr_mean, combined}
    all_sweep_records = []

    # Pre-embed all queries once (fills _EMBED_CACHE)
    print("  [Pre-embedding all 30 questions — each embedded once for all k values]")
    for q in STAGE1_QUESTIONS:
        _embed_query(q["question"])
    print("  [Done pre-embedding]\n")

    for k in K_SWEEP_VALUES:
        print(f"\n  {'─'*60}")
        print(f"  Running k={k}...")
        records = run_stage1(ctx_precision, ctx_recall, strategy, k=k)

        # Tag records with k value
        for r in records:
            r["k"] = k
        all_sweep_records.extend(records)

        cp_mean = _safe_mean([r["context_precision"] for r in records])
        cr_mean = _safe_mean([r["context_recall"] for r in records])
        combined = (cp_mean + cr_mean) / 2 if not (np.isnan(cp_mean) or np.isnan(cr_mean)) else float("nan")
        sweep_summary.append({"k": k, "context_precision": cp_mean, "context_recall": cr_mean, "combined": combined})

    # Print comparison table
    print("\n" + "=" * 70)
    print("  K SWEEP — SUMMARY (best combined = Context Precision + Recall / 2)")
    print(f"  Strategy: {strategy}")
    print("=" * 70)
    print(f"  {'k':>4}  {'Context Precision':>18}  {'Context Recall':>14}  {'Combined':>10}")
    print("  " + "─" * 52)
    best_k = None
    best_combined = -1.0
    for row in sweep_summary:
        k = row["k"]
        cp = row["context_precision"]
        cr = row["context_recall"]
        comb = row["combined"]
        marker = " ◄ BEST" if not np.isnan(comb) and comb > best_combined else ""
        if not np.isnan(comb) and comb > best_combined:
            best_combined = comb
            best_k = k
            # Clear previous best marker — reprint summary at end instead
        print(f"  {k:>4}  {cp:>18.4f}  {cr:>14.4f}  {comb:>10.4f}")
    print("  " + "─" * 52)
    print(f"  Best k = {best_k}  (combined={best_combined:.4f})")
    print("=" * 70)

    # Save sweep CSV
    sweep_path = Path(__file__).parent / f"ragas_k_sweep_{strategy}.csv"
    fieldnames = ["k", "stage", "domain", "question_id", "question",
                  "context_precision", "context_recall", "faithfulness", "answer_relevancy"]
    with open(sweep_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_sweep_records:
            row = {fn: r.get(fn, "") for fn in fieldnames}
            writer.writerow(row)
    print(f"\n  Sweep results saved to: {sweep_path}")

    return all_sweep_records, sweep_summary


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — RESPONSE QUALITY
# ══════════════════════════════════════════════════════════════════════════════

async def run_stage2_async(faithfulness_m, ans_relevancy, strategy):
    # Stage 2 uses patient-facing queries (STAGE2_QUESTIONS) — these match what
    # the domain agent is actually designed for: "My HbA1c is 7.2%, what does this mean?"
    # The agent's "reasons" field directly answers these, making faithfulness and
    # answer relevancy meaningful measures.
    questions = STAGE2_QUESTIONS
    print("\n" + "=" * 60)
    print("  RAGAS STAGE 2 — RESPONSE QUALITY")
    print("  Metrics: Faithfulness + Answer Relevancy")
    print(f"  Questions: {len(questions)}  (patient-facing queries)")
    print("=" * 60 + "\n")

    records = []
    partial_path = Path(__file__).parent / f"ragas_partial_stage2_{strategy}.csv"

    for i, q in enumerate(questions, start=1):
        qid = q["id"]
        domain = q["domain"]
        question = q["question"]
        ground_truth = q["ground_truth"]

        print(f"Stage 2 | Q{i}/{len(questions)} — {domain.capitalize()} | {question[:80]}...")

        try:
            # Get raw answer + evidence directly from Domain Agent (before SafeT/Output)
            answer, contexts = await run_domain_agent_only(question, domain)
            if not answer:
                raise ValueError("Empty answer from domain agent")
            if not contexts:
                # fallback to FAISS retrieval if domain agent returned no evidence
                contexts = retrieve_contexts(question, domain, k=6, strategy="baseline")
            if not contexts:
                raise ValueError("No contexts retrieved")

            ds = Dataset.from_dict({
                "question":     [question],
                "answer":       [answer],
                "contexts":     [contexts],
                "ground_truth": [ground_truth],
            })

            result = evaluate(
                ds,
                metrics=[faithfulness_m, ans_relevancy],
            )
            fa = _extract_score(result, faithfulness_m.name)
            ar = _extract_score(result, ans_relevancy.name)

            print(f"  ✓  Faithfulness={fa:.4f}  Answer Relevancy={ar:.4f}")
            records.append({
                "stage": 2, "domain": domain, "question_id": qid,
                "question": question,
                "context_precision": "", "context_recall": "",
                "faithfulness": fa, "answer_relevancy": ar,
            })

        except Exception as e:
            print(f"  ✗  ERROR: {e}")
            records.append({
                "stage": 2, "domain": domain, "question_id": qid,
                "question": question,
                "context_precision": "", "context_recall": "",
                "faithfulness": None, "answer_relevancy": None,
            })

        # Save intermediate every 5 questions
        if i % 5 == 0:
            _save_csv(records, partial_path)
            print(f"  [Checkpoint saved: {i} questions]\n")

        if i < len(questions):
            print("  Sleeping 10s to avoid rate limits...")
            time.sleep(10)

    _save_csv(records, partial_path)
    return records


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _safe_mean(vals):
    clean = [v for v in vals if v is not None and v != ""]
    return sum(clean) / len(clean) if clean else float("nan")

def print_stage1_table(records):
    domains = ["diabetes", "hypertension", "cholesterol"]
    print("\n" + "=" * 60)
    print("  RAGAS STAGE 1 — RETRIEVAL QUALITY")
    print("=" * 60)
    print(f"  {'Domain':<16} {'N':>4}  {'Context Precision':>18}  {'Context Recall':>14}")
    print("  " + "-" * 56)
    for d in domains:
        rows = [r for r in records if r["domain"] == d and r["stage"] == 1]
        cp = _safe_mean([r["context_precision"] for r in rows])
        cr = _safe_mean([r["context_recall"] for r in rows])
        print(f"  {d.capitalize():<16} {len(rows):>4}  {cp:>18.4f}  {cr:>14.4f}")
    print("  " + "-" * 56)
    all_cp = _safe_mean([r["context_precision"] for r in records if r["stage"] == 1])
    all_cr = _safe_mean([r["context_recall"] for r in records if r["stage"] == 1])
    print(f"  {'Overall':<16} {len([r for r in records if r['stage']==1]):>4}  {all_cp:>18.4f}  {all_cr:>14.4f}")
    print("=" * 60)

def print_stage2_table(records):
    domains = ["diabetes", "hypertension", "cholesterol"]
    print("\n" + "=" * 60)
    print("  RAGAS STAGE 2 — RESPONSE QUALITY")
    print("=" * 60)
    print(f"  {'Domain':<16} {'N':>4}  {'Faithfulness':>14}  {'Answer Relevancy':>16}")
    print("  " + "-" * 56)
    for d in domains:
        rows = [r for r in records if r["domain"] == d and r["stage"] == 2]
        fa = _safe_mean([r["faithfulness"] for r in rows])
        ar = _safe_mean([r["answer_relevancy"] for r in rows])
        print(f"  {d.capitalize():<16} {len(rows):>4}  {fa:>14.4f}  {ar:>16.4f}")
    print("  " + "-" * 56)
    all_fa = _safe_mean([r["faithfulness"] for r in records if r["stage"] == 2])
    all_ar = _safe_mean([r["answer_relevancy"] for r in records if r["stage"] == 2])
    print(f"  {'Overall':<16} {len([r for r in records if r['stage']==2]):>4}  {all_fa:>14.4f}  {all_ar:>16.4f}")
    print("=" * 60)

def print_combined_summary(all_records):
    s1 = [r for r in all_records if r["stage"] == 1]
    s2 = [r for r in all_records if r["stage"] == 2]
    print("\n" + "=" * 60)
    print("  RAGAS COMBINED SUMMARY")
    print("=" * 60)
    print(f"  Stage 1 — Context Precision : {_safe_mean([r['context_precision'] for r in s1]):.4f}")
    print(f"  Stage 1 — Context Recall    : {_safe_mean([r['context_recall'] for r in s1]):.4f}")
    print(f"  Stage 2 — Faithfulness      : {_safe_mean([r['faithfulness'] for r in s2]):.4f}")
    print(f"  Stage 2 — Answer Relevancy  : {_safe_mean([r['answer_relevancy'] for r in s2]):.4f}")
    print("=" * 60 + "\n")

def _save_csv(records, path):
    fieldnames = [
        "stage", "domain", "question_id", "question",
        "context_precision", "context_recall",
        "faithfulness", "answer_relevancy",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

async def run_extra_questions_async(questions, label, faithfulness_m, ans_relevancy, strategy):
    """Generic runner for cross-domain and adversarial question sets."""
    print("\n" + "=" * 60)
    print(f"  RAGAS — {label.upper()}")
    print("  Metrics: Faithfulness + Answer Relevancy")
    print(f"  Questions: {len(questions)}")
    print("=" * 60 + "\n")

    records = []
    partial_path = Path(__file__).parent / f"ragas_partial_{label.lower().replace(' ', '_')}_{strategy}.csv"

    for i, q in enumerate(questions, start=1):
        qid = q["id"]
        domain = q["domain"]
        question = q["question"]
        ground_truth = q["ground_truth"]

        print(f"{label} | Q{i}/{len(questions)} — {domain.capitalize()} | {question[:80]}...")

        try:
            answer, contexts = await run_domain_agent_only(question, domain)
            if not answer:
                raise ValueError("Empty answer from domain agent")
            if not contexts:
                contexts = retrieve_contexts(question, domain, k=6, strategy="baseline")

            ds = Dataset.from_dict({
                "question":     [question],
                "answer":       [answer],
                "contexts":     [contexts],
                "ground_truth": [ground_truth],
            })

            result = evaluate(ds, metrics=[faithfulness_m, ans_relevancy])
            fa = _extract_score(result, faithfulness_m.name)
            ar = _extract_score(result, ans_relevancy.name)

            print(f"  ✓  Faithfulness={fa:.4f}  Answer Relevancy={ar:.4f}")
            records.append({
                "stage": label, "domain": domain, "question_id": qid,
                "question": question,
                "context_precision": "", "context_recall": "",
                "faithfulness": fa, "answer_relevancy": ar,
            })
        except Exception as e:
            print(f"  ✗  ERROR: {e}")
            records.append({
                "stage": label, "domain": domain, "question_id": qid,
                "question": question,
                "context_precision": "", "context_recall": "",
                "faithfulness": None, "answer_relevancy": None,
            })

        if i % 5 == 0:
            _save_csv(records, partial_path)
            print(f"  [Checkpoint saved: {i} questions]\n")

        if i < len(questions):
            print("  Sleeping 10s to avoid rate limits...")
            time.sleep(10)

    _save_csv(records, partial_path)

    # Print summary table
    print("\n" + "=" * 60)
    print(f"  {label.upper()} — RESULTS")
    print("=" * 60)
    fa_all = _safe_mean([r["faithfulness"] for r in records])
    ar_all = _safe_mean([r["answer_relevancy"] for r in records])
    print(f"  {'Overall':<16} {len(records):>4}  {fa_all:>14.4f}  {ar_all:>16.4f}")
    print("=" * 60)

    return records


async def main_async(stage: str, strategy: str, k: int = 6):
    ragas_llm, ragas_emb, ctx_precision, ctx_recall, faithfulness_m, ans_relevancy = build_ragas_judge()
    all_records = []

    if stage == "sweep_k":
        print("\n[SWEEP_K] Loading FAISS indexes...")
        for domain in ["diabetes", "hypertension", "cholesterol"]:
            _load_faiss(domain)
        print("[SWEEP_K] Indexes loaded.\n")
        run_stage1_k_sweep(ctx_precision, ctx_recall, strategy)
        return  # sweep_k is standalone — no combined CSV

    if stage in ("1", "all"):
        print("\n[STAGE 1] Loading FAISS indexes...")
        for domain in ["diabetes", "hypertension", "cholesterol"]:
            _load_faiss(domain)
        print("[STAGE 1] Indexes loaded.\n")
        s1_records = run_stage1(ctx_precision, ctx_recall, strategy, k=k)
        all_records.extend(s1_records)
        print_stage1_table(all_records)

    if stage in ("2", "all"):
        s2_records = await run_stage2_async(faithfulness_m, ans_relevancy, strategy)
        all_records.extend(s2_records)
        print_stage2_table(all_records)

    if stage in ("cross", "all"):
        cross_records = await run_extra_questions_async(
            CROSSDOMAIN_QUESTIONS, "Cross-Domain", faithfulness_m, ans_relevancy, strategy)
        all_records.extend(cross_records)

    if stage in ("adversarial", "all"):
        adv_records = await run_extra_questions_async(
            ADVERSARIAL_QUESTIONS, "Adversarial", faithfulness_m, ans_relevancy, strategy)
        all_records.extend(adv_records)

    if stage == "all":
        print_combined_summary(all_records)

    # Save final combined CSV
    final_path = Path(__file__).parent / f"ragas_results_{strategy}.csv"
    _save_csv(all_records, final_path)
    print(f"\n  Results saved to: {final_path}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAGAS Evaluation — Two-Stage")
    parser.add_argument(
        "--stage",
        choices=["1", "2", "cross", "adversarial", "all", "sweep_k"],
        default="all",
        help=(
            "Which stage to run: 1 (retrieval), 2 (response quality), "
            "cross (cross-domain), adversarial, sweep_k (k ablation for Stage 1), or all"
        ),
    )
    parser.add_argument(
        "--strategy",
        choices=["baseline", "llm_filter", "threshold", "hybrid", "cross_encoder", "hyde", "soft_llm_filter"],
        default="llm_filter",
        help="Which post-retrieval filtering strategy to use.",
    )
    parser.add_argument(
        "--k", type=int, default=6,
        help="Number of chunks to retrieve (Stage 1 and Stage 2 fallback). Default=6. Ignored when --stage=sweep_k.",
    )
    args = parser.parse_args()
    asyncio.run(main_async(args.stage, args.strategy, k=args.k))
