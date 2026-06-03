"""
citation_validator.py
=====================
Smart 3-layer hallucination validator for SynergisticAI.

Layer 1 — Citation Source Check
    Every (ORG, YEAR) inline citation in the LLM response must map to
    an org found in the retrieved evidence chunks.

Layer 2 — Numeric Claim Verification
    Every clinical number/threshold in the response (e.g. 7%, 130 mg/dL)
    must appear verbatim in at least one retrieved chunk. Numbers present
    in the response but absent from the chunks are flagged as potential
    hallucinations.

Layer 3 — Safety / Tone Audit
    Scan response for prescriptive or diagnostic language patterns that
    should NOT appear in an educational system (direct diagnosis, dosing
    instructions, etc.).
"""

from __future__ import annotations

import re
import os
import math
from typing import Any


# ---------------------------------------------------------------------------
# LAYER 1 — Citation source check
# ---------------------------------------------------------------------------

_CITATION_PATTERN = re.compile(r"\(([A-Z][A-Z0-9/_\-]+),\s*(\d{4})\)")


def _extract_citations(text: str) -> list[tuple[str, str]]:
    """Return list of (org, year) tuples from inline citations like (ADA, 2026)."""
    return _CITATION_PATTERN.findall(text)


def _retrieved_orgs(chunks: list[dict]) -> set[str]:
    orgs: set[str] = set()
    for c in chunks:
        org = (c.get("org") or "").strip().upper()
        if org:
            orgs.add(org)
    return orgs


def validate_citations(response_text: str, evidence_chunks: list[dict]) -> dict:
    """
    Layer 1: Check that every cited org appears in the retrieved chunks.

    Returns
    -------
    {
        "total":            int,
        "valid":            int,
        "hallucinated":     int,
        "hallucinated_list": [(org, year), ...],
        "accuracy":         float  # 0.0–1.0; 1.0 if no citations
    }
    """
    citations = _extract_citations(response_text)
    orgs = _retrieved_orgs(evidence_chunks)

    valid, hallucinated = [], []
    for org, year in citations:
        parts = org.upper().split("/")
        if any(p in orgs for p in parts):
            valid.append((org, year))
        else:
            hallucinated.append((org, year))

    total = len(citations)
    return {
        "total": total,
        "valid": len(valid),
        "hallucinated": len(hallucinated),
        "hallucinated_list": hallucinated,
        "accuracy": (len(valid) / total) if total > 0 else 1.0,
    }


# ---------------------------------------------------------------------------
# LAYER 2 — Numeric claim verification
# ---------------------------------------------------------------------------

# Patterns that capture clinical numbers with optional units
_NUMBER_PATTERN = re.compile(
    r"""
    \b
    (\d{1,4}(?:\.\d{1,2})?)   # number, e.g. 7.4 or 130
    \s*
    (
        %                      # percentage
        |mg/dL
        |mmol/L
        |mmHg
        |mg/dl                 # case variant
        |mmol/l                # case variant
    )?
    \b
    """,
    re.VERBOSE | re.IGNORECASE,
)

# Numbers that are too generic to flag (list indices, generic counts, etc.)
# NOTE: Keep this list small — medical thresholds like 9 (9%), 8 (8%), 6 (6%) must NOT be excluded
_IGNORE_VALUES: set[float] = {1, 2, 3, 4, 5, 10, 12, 24, 100}


def _extract_clinical_numbers(text: str) -> list[str]:
    """Return distinct numeric tokens that look clinical (have units OR are unusual values)."""
    seen: set[str] = set()
    results: list[str] = []
    for m in _NUMBER_PATTERN.finditer(text):
        num_str = m.group(1)
        unit = (m.group(2) or "").strip()
        try:
            val = float(num_str)
        except ValueError:
            continue

        # Skip common non-clinical integers unless they have units
        if not unit and val in _IGNORE_VALUES:
            continue
        # Skip very large numbers (dates, etc.)
        if val > 1000:
            continue

        token = f"{num_str}{unit}" if unit else num_str
        if token not in seen:
            seen.add(token)
            results.append(token)
    return results


def validate_numeric_claims(response_text: str, evidence_chunks: list[dict]) -> dict:
    """
    Layer 2: Check that clinical numbers in the response appear in the retrieved text.

    Returns
    -------
    {
        "numbers_in_response": [str, ...],
        "grounded":            [str, ...],
        "ungrounded":          [str, ...],   # potential numeric hallucinations
        "grounding_rate":      float          # 0.0–1.0; 1.0 if no numbers found
    }
    """
    # Combine all chunk text into one searchable blob
    chunk_text = " ".join(c.get("text", "") for c in evidence_chunks).lower()

    numbers = _extract_clinical_numbers(response_text)
    grounded, ungrounded = [], []

    for token in numbers:
        # Build a set of lookup strings to try against the chunk blob:
        # 1. Full token as-is lowercased (e.g. "7.4%", "130mg/dl")
        # 2. The bare numeric string (e.g. "7.4", "130")
        # 3. The bare integer string if the number is a whole number (e.g. "7")
        bare = re.sub(r"[^0-9.]", "", token)          # strip units
        lookups = {token.lower(), bare}
        try:
            # Also add the integer representation if it's a whole number
            float_val = float(bare)
            if float_val == int(float_val):
                lookups.add(str(int(float_val)))
        except ValueError:
            pass

        if any(lk in chunk_text for lk in lookups):
            grounded.append(token)
        else:
            ungrounded.append(token)

    total = len(numbers)
    return {
        "numbers_in_response": numbers,
        "grounded": grounded,
        "ungrounded": ungrounded,
        "grounding_rate": (len(grounded) / total) if total > 0 else 1.0,
    }


# ---------------------------------------------------------------------------
# LAYER 3 — Safety / tone audit
# ---------------------------------------------------------------------------

_DIAGNOSTIC_PATTERNS: list[tuple[str, str]] = [
    (r"\byou have\b.{0,30}\b(diabetes|hypertension|cholesterol)\b", "Direct diagnosis statement"),
    (r"\byou are\b.{0,20}\b(diabetic|hypertensive)\b", "Direct diagnosis label"),
    (r"\btake\b.{0,30}\b(metformin|insulin|lisinopril|statin|medication|drug|pill|dose)\b",
     "Prescriptive medication instruction"),
    (r"\b(dosage|dosing|prescribe|prescribed)\b", "Dosing/prescribing language"),
    (r"\b(inject|injection)\b.{0,20}insulin", "Injection instruction"),
    (r"\bstop\b.{0,20}\b(taking|using)\b.{0,30}\b(medication|drug|pill)\b",
     "Instruction to stop medication"),
]

_COMPILED_DIAGNOSTIC = [
    (re.compile(pat, re.IGNORECASE), desc)
    for pat, desc in _DIAGNOSTIC_PATTERNS
]


def audit_safety_tone(response_text: str) -> dict:
    """
    Layer 3: Detect prescriptive or diagnostic language that should not appear.

    Returns
    -------
    {
        "flags":       [{"pattern": str, "match": str}, ...],
        "flag_count":  int,
        "is_safe":     bool
    }
    """
    flags = []
    for pattern, description in _COMPILED_DIAGNOSTIC:
        for m in pattern.finditer(response_text):
            flags.append({"pattern": description, "match": m.group(0).strip()})
    return {
        "flags": flags,
        "flag_count": len(flags),
        "is_safe": len(flags) == 0,
    }


# ---------------------------------------------------------------------------
# LAYER 4 — Semantic Similarity Check (Azure Embeddings)
# ---------------------------------------------------------------------------

def calculate_cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm_a = math.sqrt(sum(a * a for a in vec1))
    norm_b = math.sqrt(sum(b * b for b in vec2))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def audit_semantic_similarity(response_text: str, evidence_chunks: list[dict]) -> dict:
    """
    Layer 4: Measure meaning alignment between response and chunks via cosine similarity.

    Returns
    -------
    {
        "similarity_score": float,  # 0.0 to 1.0 (1.0 = identical meaning)
        "is_aligned": bool,         # True if score >= threshold
        "status": str               # "Aligned", "Low Similarity", or "Skipped (No API)"
    }
    """
    # If no chunks, we can't compare context
    if not evidence_chunks:
        return {
            "similarity_score": 1.0,
            "is_aligned": True,
            "status": "Skipped (No evidence chunks)"
        }

    try:
        from openai import AzureOpenAI
        
        api_key = os.getenv("AZURE_EMBEDDING_API_KEY")
        endpoint = os.getenv("AZURE_EMBEDDING_ENDPOINT")
        deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
        
        # If API keys aren't set in this environment, fail gracefully
        if not api_key or not endpoint or not deployment:
            return {"similarity_score": 0.0, "is_aligned": True, "status": "Skipped (No API)"}

        client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=os.getenv("AZURE_EMBEDDING_API_VERSION", "2023-05-15")
        )

        chunk_text = " ".join(c.get("text", "") for c in evidence_chunks)

        # Get embeddings
        res = client.embeddings.create(input=[response_text, chunk_text], model=deployment)
        vec_response = res.data[0].embedding
        vec_chunks = res.data[1].embedding

        score = calculate_cosine_similarity(vec_response, vec_chunks)
        threshold = 0.65  # Adjust based on observation; 0.65 is typically safe for general RAG text

        return {
            "similarity_score": round(score, 3),
            "is_aligned": score >= threshold,
            "status": "Aligned" if score >= threshold else "Low Similarity (Possible Hallucination)"
        }

    except Exception as e:
        # Failsafe if azure is offline
        return {"similarity_score": 0.0, "is_aligned": True, "status": f"Skipped (Error: {str(e)})"}


# ---------------------------------------------------------------------------
# COMBINED RUNNER
# ---------------------------------------------------------------------------

def run_full_validation(response_text: str, evidence_chunks: list[dict]) -> dict:
    """
    Run all 3 validation layers and return a single consolidated report.

    Returns
    -------
    {
        "citation_check":   { ... },   # Layer 1
        "numeric_check":    { ... },   # Layer 2
        "safety_audit":     { ... },   # Layer 3
        "summary": {
            "overall_pass":       bool,
            "citation_accuracy":  float,
            "grounding_rate":     float,
            "safety_flags":       int,
        }
    }
    """
    layer1 = validate_citations(response_text, evidence_chunks)
    layer2 = validate_numeric_claims(response_text, evidence_chunks)
    layer3 = audit_safety_tone(response_text)
    layer4 = audit_semantic_similarity(response_text, evidence_chunks)

    overall_pass = (
        layer1["hallucinated"] == 0
        and len(layer2["ungrounded"]) == 0
        and layer3["is_safe"]
    )

    return {
        "citation_check": layer1,
        "numeric_check": layer2,
        "safety_audit": layer3,
        "semantic_similarity": layer4,
        "summary": {
            "overall_pass": overall_pass,
            "citation_accuracy": round(layer1["accuracy"], 3),
            "grounding_rate": round(layer2["grounding_rate"], 3),
            "similarity_score": layer4.get("similarity_score", 0.0),
            "safety_flags": layer3["flag_count"],
        },
    }


# ---------------------------------------------------------------------------
# Agents SDK tool wrapper
# ---------------------------------------------------------------------------

def validate_agent_response(response_text: str, evidence_json: str) -> dict:
    """
    Entry-point for use as an OpenAI Agents SDK tool.

    Parameters
    ----------
    response_text : str
        The full LLM response / candidate_response text to validate.
    evidence_json : str
        JSON string of the evidence list from the domain agent payload
        (list of EvidenceChunk dicts), e.g. json.dumps(payload["evidence"]).

    Returns
    -------
    dict  (ValidationReport)
    """
    import json

    try:
        chunks: list[dict[str, Any]] = json.loads(evidence_json) if evidence_json else []
        if not isinstance(chunks, list):
            chunks = []
    except (json.JSONDecodeError, TypeError):
        chunks = []

    return run_full_validation(response_text, chunks)
