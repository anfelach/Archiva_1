# src/ask_rag.py
import os, json
import argparse
from pathlib import Path
from typing import List, Dict

import numpy as np
import faiss
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from openai import AzureOpenAI

# -----------------------------
# Config
# -----------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Lower TOP_K to reduce repetition (you can override via --top_k)
TOP_K = 3

# Default domain; override via --domain or env DOMAIN
DEFAULT_DOMAIN = os.getenv("DOMAIN", "diabetes")


# -----------------------------
# IO
# -----------------------------
def load_meta(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


# -----------------------------
# Citation helpers
# -----------------------------
def year_from_date(date_str: str) -> str:
    if not date_str:
        return "n.d."
    return date_str[:4] if len(date_str) >= 4 else "n.d."


def build_reference_label(r: Dict) -> str:
    """
    Inline citation label for the LLM to use.
    Example: (ADA, 2026) or (AHA, 2021)
    """
    org = (r.get("org") or "").strip() or "SRC"
    year = year_from_date((r.get("published_date") or "").strip())
    return f"{org}, {year}"


def build_reference_entry(r: Dict) -> str:
    """
    Code-generated reference entry.
    Uses org_full when available and includes page range if present.
    """
    org_short = (r.get("org") or "").strip()
    org_full = (r.get("org_full") or "").strip() or org_short or "Unknown organization"

    year = year_from_date((r.get("published_date") or "").strip())
    title = (r.get("title") or "").strip() or r.get("source_id", "Untitled")
    url = (r.get("url") or "").strip()
    source_id = (r.get("source_id") or "").strip()

    page_start = r.get("page_start")
    page_end = r.get("page_end")
    page_part = ""
    if isinstance(page_start, int) and isinstance(page_end, int):
        if page_start == page_end:
            page_part = f" (p. {page_start})"
        else:
            page_part = f" (pp. {page_start}–{page_end})"

    parts = [f"{org_full} ({year}). {title}{page_part}."]
    if url:
        parts.append(url)
    if source_id:
        parts.append(f"[{source_id}]")
    return " ".join(parts)


# -----------------------------
# Retrieval
# -----------------------------
def retrieve(query: str, index, meta_rows: List[Dict], embedder, top_k: int) -> List[Dict]:
    qv = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    scores, ids = index.search(qv, top_k)

    out = []
    for s, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue
        r = meta_rows[idx]
        out.append({
            "score": float(s),
            "domain": r.get("domain", ""),
            "source_id": r.get("source_id", ""),
            "org": r.get("org", ""),
            "org_full": r.get("org_full", ""),
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "published_date": r.get("published_date", ""),
            "accessed_date": r.get("accessed_date", ""),
            "source_file": r.get("source_file", ""),
            "source_path": r.get("source_path", ""),
            "chunk_id": r.get("chunk_id", ""),
            "chunk_uid": r.get("chunk_uid", ""),
            "page_start": r.get("page_start", None),
            "page_end": r.get("page_end", None),
            "text": r.get("text", "")
        })
    return out


def unique_sources(chunks: List[Dict]) -> List[Dict]:
    seen = set()
    sources = []
    for c in chunks:
        sid = (c.get("source_id") or "").strip()
        if not sid or sid in seen:
            continue
        seen.add(sid)
        sources.append(c)
    return sources


def dedupe_chunks_by_source(chunks: List[Dict], max_per_source: int = 1) -> List[Dict]:
    """
    Keep only the top-N chunks per source_id to avoid repetitive context.
    """
    out = []
    counts: Dict[str, int] = {}
    for c in chunks:
        sid = (c.get("source_id") or "").strip()
        if not sid:
            continue
        counts.setdefault(sid, 0)
        if counts[sid] >= max_per_source:
            continue
        counts[sid] += 1
        out.append(c)
    return out


# -----------------------------
# Safety / UX
# -----------------------------
def looks_like_command(q: str) -> bool:
    ql = q.strip().lower()
    if not ql:
        return True
    command_starts = ("python ", "py ", "pip ", "conda ", "cd ", "dir", "ls", "mkdir ", "rm ", "del ")
    if ql.startswith(command_starts):
        return True
    if ql.endswith((".py", ".exe", ".bat")):
        return True
    return False


def format_sources_for_llm(chunks: List[Dict]) -> str:
    """
    Provide sources with stable keys (source_id + label) for inline citations.
    """
    blocks = []
    for c in chunks:
        label = build_reference_label(c)  # e.g. "WHO, 2021"
        sid = c.get("source_id", "")
        ps = c.get("page_start")
        pe = c.get("page_end")
        cid = c.get("chunk_id")
        blocks.append(
            f"[{sid} | {label} | pages {ps}–{pe} | chunk {cid}]\n{c['text']}"
        )
    return "\n\n".join(blocks)


def build_system_prompt(domain: str) -> str:
    domain = (domain or "").strip().lower()
    domain_phrase = f"medical information assistant for the {domain} domain" if domain else "medical information assistant"

    return (
        f"You are a {domain_phrase} for educational purposes only.\n"
        "- Use ONLY the provided sources.\n"
        "- If the sources do not contain the answer, say so.\n"
        "- Do NOT diagnose, prescribe, or give dosing instructions.\n"
        "- Encourage consulting a licensed healthcare professional for personal decisions.\n"
        "- Add inline citations for factual claims using the provided labels, e.g., (ADA, 2026), (WHO, 2024), (AHA, 2021).\n"
        "- NEVER write a references list. The system will print references separately.\n"
        "- Do not repeat the answer."
    )


def build_user_prompt(question: str, sources_context: str) -> str:
    return (
        f"Question:\n{question}\n\n"
        f"Sources:\n{sources_context}\n\n"
        "Write a clear, well-structured answer. After important factual statements, add an inline citation in parentheses "
        "using ONLY the provided labels (like ADA, 2026 / WHO, 2024 / CDC, 2024 / AHA, 2021). "
        "If sources disagree, mention it with citations. "
        "Do NOT include a references section."
    )


# -----------------------------
# Main
# -----------------------------
def main(domain: str, top_k: int):
    load_dotenv()

    index_dir = Path("index") / domain
    faiss_path = index_dir / "index.faiss"
    meta_path = index_dir / "meta.jsonl"

    if not faiss_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Index files not found for domain='{domain}'. Expected:\n"
            f"- {faiss_path}\n- {meta_path}\n"
            f"Run: python src/build_index.py --domain {domain}"
        )

    index = faiss.read_index(str(faiss_path))
    meta_rows = load_meta(meta_path)
    embedder = SentenceTransformer(EMBED_MODEL)

    client = AzureOpenAI(
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
    )
    deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
    if not deployment:
        raise ValueError("Missing AZURE_OPENAI_DEPLOYMENT_NAME in environment (.env).")

    print(f"✅ Ready ({domain}). Type a question (or 'exit').")

    while True:
        q = input("\n> ").strip()
        if q.lower() in {"exit", "quit"}:
            break

        if looks_like_command(q):
            print(f"Please enter a {domain}-related medical question (not a command).")
            continue

        # Retrieve and then dedupe by source to prevent repetitive answers
        chunks = retrieve(q, index, meta_rows, embedder, top_k=top_k)
        chunks = dedupe_chunks_by_source(chunks, max_per_source=1)

        if not chunks:
            print("\n--- Answer ---")
            print("I couldn't retrieve any relevant sources for that question.")
            continue

        context = format_sources_for_llm(chunks)

        system = build_system_prompt(domain)
        user = build_user_prompt(q, context)

        resp = client.chat.completions.create(
            model=deployment,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.2
        )

        print("\n--- Answer ---")
        print(resp.choices[0].message.content)

        print("\n--- References (retrieved sources) ---")
        refs = unique_sources(chunks)
        for i, r in enumerate(refs, start=1):
            print(f"{i}. {build_reference_entry(r)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--domain",
        default=DEFAULT_DOMAIN,
        choices=["diabetes", "hypertension"],
        help="Which domain index to query."
    )
    parser.add_argument("--top_k", type=int, default=TOP_K, help="How many chunks to retrieve.")
    args = parser.parse_args()
    main(args.domain, args.top_k)
