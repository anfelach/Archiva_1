# src/agents/diabetes.py
import os
import json
from pathlib import Path
from typing import List, Dict

import numpy as np
import faiss
from dotenv import load_dotenv
from openai import AzureOpenAI


def load_index(index_type: str):
    """Load FAISS index and metadata for diabetes domain."""
    index_dir = Path("index") / "diabetes" / index_type
    faiss_path = index_dir / "index.faiss"
    meta_path = index_dir / "meta.jsonl"
    
    if not faiss_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Index not found: {index_dir}")
    
    index = faiss.read_index(str(faiss_path))
    
    meta = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            meta.append(json.loads(line))
    
    return index, meta


def query_index(index, meta, question: str, embedding_client, deployment: str, top_k: int = 3):
    """Query a single index and return top results."""
    response = embedding_client.embeddings.create(
        input=[question],
        model=deployment
    )
    
    qv = np.array([response.data[0].embedding], dtype=np.float32)
    scores, ids = index.search(qv, top_k)
    
    results = []
    for s, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue
        results.append({
            "score": float(s),
            **meta[idx]
        })
    
    return results


def diabetes_agent(user_input: str) -> Dict:
    """
    Diabetes domain agent that queries BOTH guidelines and patient cases.
    """
    load_dotenv()
    
    # Load Azure clients
    embedding_client = AzureOpenAI(
        api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
        azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT"),
        api_version=os.getenv("AZURE_EMBEDDING_API_VERSION")
    )
    embedding_deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
    
    llm_client = AzureOpenAI(
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION")
    )
    llm_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
    
    # Load both indexes
    guidelines_index, guidelines_meta = load_index("guidelines")
    cases_index, cases_meta = load_index("cases")
    
    # Query both indexes
    guidelines = query_index(
        guidelines_index, guidelines_meta, user_input, 
        embedding_client, embedding_deployment, top_k=3
    )
    
    cases = query_index(
        cases_index, cases_meta, user_input,
        embedding_client, embedding_deployment, top_k=2
    )
    
    # Build context from both sources
    context_parts = []
    
    if guidelines:
        context_parts.append("CLINICAL GUIDELINES:")
        for i, g in enumerate(guidelines, 1):
            org = g.get("org", "SOURCE")
            year = g.get("published_date", "")[:4]
            text = g.get("text", "")
            context_parts.append(f"\n[{org}, {year}]\n{text}")
    
    if cases:
        context_parts.append("\n\nSIMILAR PATIENT CASES:")
        for i, c in enumerate(cases, 1):
            case_id = c.get("case_id", f"Case {i}")
            text = c.get("text", "")
            # Show only first 500 chars of case
            context_parts.append(f"\n{case_id}:\n{text[:500]}...")
    
    context = "\n".join(context_parts)
    
    # Build prompt
    system_prompt = """You are a diabetes medical information assistant.
- Use ONLY the provided guidelines and patient cases.
- Add inline citations like (ADA, 2023) for guidelines.
- Reference case examples when relevant.
- Do NOT diagnose or prescribe."""
    
    user_prompt = f"""Question: {user_input}

Sources:
{context}

Provide a clear answer using the guidelines and referencing similar patient cases when helpful."""
    
    # Generate answer
    response = llm_client.chat.completions.create(
        model=llm_deployment,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2
    )
    
    answer = response.choices[0].message.content
    
    return {
        "domain": "diabetes",
        "answer": answer,
        "guidelines_used": len(guidelines),
        "cases_used": len(cases)
    }
