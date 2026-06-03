import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from agents import function_tool
from dotenv import load_dotenv
from src.agents_sdk.schemas import EvidenceChunk
from src.agents_sdk.tools.text_utils import clean_for_json, truncate_text

load_dotenv()

_EMBEDDING_CLIENT = None
_EMBEDDING_DEPLOYMENT = None
_INDICES: List[Tuple[str, Any]] = []          # [(label, faiss_index)]
_METAS: List[Tuple[str, List[Dict[str, Any]]]] = []  # [(label, meta_list)]
_LAST_RESULTS: List["EvidenceChunk"] = []     # cache for model_validator recovery

def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]

def _load_meta(path: Path) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        items = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        return items
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict) and isinstance(obj.get("items"), list):
        return obj["items"]
    return [obj]


def _extract(meta_row: Dict[str, Any]) -> Tuple[str, str, str, str, str, str, str, Any, Any]:
    """Extract and clean text, source, chunk_id, citation metadata, and page numbers."""
    text = (
        meta_row.get("text")
        or meta_row.get("chunk")
        or meta_row.get("content")
        or meta_row.get("page_content")
        or meta_row.get("document")
        or ""
    )
    source = (
        meta_row.get("source")
        or meta_row.get("filename")
        or meta_row.get("file")
        or meta_row.get("doc")
        or meta_row.get("path")
        or ""
    )
    chunk_id = str(
        meta_row.get("chunk_id")
        or meta_row.get("id")
        or meta_row.get("uid")
        or ""
    )

    org = str(meta_row.get("org") or "")
    org_full = str(meta_row.get("org_full") or "")
    published_date = str(meta_row.get("published_date") or "")
    title = str(meta_row.get("title") or "")
    url = str(meta_row.get("url") or "")

    # Clean all fields to ensure JSON safety
    text = clean_for_json(text)
    source = clean_for_json(source)
    chunk_id = clean_for_json(chunk_id)
    org = clean_for_json(org)
    org_full = clean_for_json(org_full)
    published_date = clean_for_json(published_date)
    title = clean_for_json(title)
    url = clean_for_json(url)

    page_start = meta_row.get("page_start")
    page_end = meta_row.get("page_end")

    return text, source, chunk_id, org, org_full, published_date, title, url, page_start, page_end

def _lazy_load() -> None:
    global _EMBEDDING_CLIENT, _EMBEDDING_DEPLOYMENT, _INDICES, _METAS
    if _EMBEDDING_CLIENT is not None and _INDICES and _METAS:
        return

    import faiss  # type: ignore
    from openai import AzureOpenAI

    # Azure embedding client — must match the model used to BUILD the indexes
    _EMBEDDING_CLIENT = AzureOpenAI(
        api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
        azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT"),
        api_version=os.getenv("AZURE_EMBEDDING_API_VERSION"),
    )
    _EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")

    root = _project_root()
    base = root / "index" / "diabetes"
    subdirs = [p for p in base.iterdir() if p.is_dir()]

    for sd in subdirs:
        faiss_path = sd / "index.faiss"
        meta_path = sd / "meta.jsonl"
        if not faiss_path.exists() or not meta_path.exists():
            continue

        index = faiss.read_index(str(faiss_path))
        meta = _load_meta(meta_path)

        label = sd.name  # cases / guidelines
        _INDICES.append((label, index))
        _METAS.append((label, meta))

def _embed(q: str) -> np.ndarray:
    """Embed query using Azure OpenAI — must match the model used to build the FAISS indexes."""
    import time as _time
    last_err = None
    for attempt in range(5):
        try:
            response = _EMBEDDING_CLIENT.embeddings.create(
                input=[q],
                model=_EMBEDDING_DEPLOYMENT,
            )
            v = np.array(response.data[0].embedding, dtype="float32")
            norm = np.linalg.norm(v)
            if norm > 0:
                v = v / norm
            return v
        except Exception as e:
            last_err = e
            wait = 2 ** attempt  # 1, 2, 4, 8, 16 s
            print(f"[diabetes_retrieve] _embed attempt {attempt+1} failed: {e}. Retrying in {wait}s...")
            _time.sleep(wait)
    print(f"[diabetes_retrieve] _embed failed after 5 attempts: {last_err}")
    return np.array([], dtype="float32")

def _keyword_search(query: str, k: int) -> List[EvidenceChunk]:
    """BM25-style keyword fallback used when the embedding API is unavailable."""
    import re
    _STOPWORDS = {
        "is", "are", "the", "a", "an", "and", "or", "of", "in", "to",
        "what", "my", "i", "at", "for", "with", "this", "that", "be",
        "it", "its", "on", "do", "did", "has", "have", "from", "by",
    }
    tokens = set(re.findall(r"\w+", query.lower())) - _STOPWORDS
    if not tokens:
        return []

    results: List[EvidenceChunk] = []
    for (label, _), (_, meta) in zip(_INDICES, _METAS):
        for chunk in meta:
            text_raw = (
                chunk.get("text") or chunk.get("chunk") or
                chunk.get("content") or chunk.get("page_content") or ""
            ).lower()
            hits = sum(1 for t in tokens if t in text_raw)
            if hits == 0:
                continue
            score = hits / len(tokens)
            text, source, chunk_id, org, org_full, published_date, title, url, page_start, page_end = _extract(chunk)
            results.append(EvidenceChunk(
                text=truncate_text(text or "", 1500),
                source=source,
                chunk_id=chunk_id,
                score=score,
                index_label=label,
                org=org,
                org_full=org_full,
                published_date=published_date,
                title=title,
                url=url,
                page_start=page_start,
                page_end=page_end,
            ))

    results.sort(key=lambda x: x.score, reverse=True)
    return results[:k]


@function_tool
def retrieve_diabetes_knowledge(query: str, k: int = 6) -> List[EvidenceChunk]:
    global _LAST_RESULTS
    _lazy_load()
    if _EMBEDDING_CLIENT is None or not _INDICES or not _METAS:
        return []

    import time as _time
    _time.sleep(0.3)  # throttle to avoid Azure rate-limit during batch evaluation
    qv = _embed(query)
    if qv.size == 0:
        print("[diabetes_retrieve] Embedding failed — using keyword fallback.")
        _LAST_RESULTS = _keyword_search(query, k)
        return _LAST_RESULTS
    qv = qv.reshape(1, -1)

    merged: List[EvidenceChunk] = []
    per_k = max(2, k // max(1, len(_INDICES)))

    for (label, index), (_, meta) in zip(_INDICES, _METAS):
        scores, idxs = index.search(qv, per_k)
        for score, i in zip(scores[0].tolist(), idxs[0].tolist()):
            if i < 0 or i >= len(meta):
                continue
            text, source, chunk_id, org, org_full, published_date, title, url, page_start, page_end = _extract(meta[i])
            merged.append(
                EvidenceChunk(
                    text=truncate_text(text or "", 1500),
                    source=source,
                    chunk_id=chunk_id,
                    score=float(score),
                    index_label=label,
                    org=org,
                    org_full=org_full,
                    published_date=published_date,
                    title=title,
                    url=url,
                    page_start=page_start,
                    page_end=page_end,
                )
            )

    merged.sort(key=lambda x: x.score, reverse=True)
    _LAST_RESULTS = merged[:k]
    return _LAST_RESULTS
