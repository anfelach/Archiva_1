import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from agents import function_tool
from dotenv import load_dotenv

load_dotenv()

_EMBEDDING_CLIENT = None
_EMBEDDING_DEPLOYMENT = None
_INDICES: List[Tuple[str, Any]] = []
_METAS: List[Tuple[str, List[Dict[str, Any]]]] = []
_LAST_RESULTS: List[Dict[str, Any]] = []  # cache for model_validator recovery


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _find_faiss_file(d: Path) -> Path:
    candidates = []
    for ext in ("*.faiss", "*.index", "*.idx"):
        candidates += list(d.glob(ext))
    if not candidates:
        candidates += [p for p in d.iterdir() if p.is_file() and "faiss" in p.name.lower()]
    if not candidates:
        raise FileNotFoundError(f"No FAISS file in {d}")
    return sorted(candidates, key=lambda p: p.stat().st_size, reverse=True)[0]


def _find_meta_file(d: Path) -> Path:
    candidates = list(d.glob("*.jsonl")) + list(d.glob("*.json"))
    if not candidates:
        raise FileNotFoundError(f"No metadata (.json/.jsonl) in {d}")
    return sorted(candidates, key=lambda p: p.stat().st_size, reverse=True)[0]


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
        return json.load(f)


def _extract(meta_row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "text": meta_row.get("text") or meta_row.get("content") or "",
        "source": meta_row.get("source") or "",
        "chunk_id": str(meta_row.get("chunk_id") or ""),
        "org": meta_row.get("org") or "",
        "org_full": meta_row.get("org_full") or "",
        "published_date": meta_row.get("published_date") or "",
        "title": meta_row.get("title") or "",
        "url": meta_row.get("url") or "",
        "page_start": meta_row.get("page_start"),
        "page_end": meta_row.get("page_end"),
        "extra": meta_row,
    }


def _lazy_load() -> None:
    global _EMBEDDING_CLIENT, _EMBEDDING_DEPLOYMENT, _INDICES, _METAS
    if _EMBEDDING_CLIENT is not None:
        return

    import faiss
    from openai import AzureOpenAI

    # Azure embedding client — must match the model used to BUILD the indexes
    _EMBEDDING_CLIENT = AzureOpenAI(
        api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
        azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT"),
        api_version=os.getenv("AZURE_EMBEDDING_API_VERSION"),
    )
    _EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")

    root = _project_root()
    base = root / "index" / "cholesterol"

    subdirs = [p for p in base.iterdir() if p.is_dir()]
    if not subdirs:
        raise FileNotFoundError(f"No subdirectories under {base}")

    for sd in subdirs:
        try:
            index = faiss.read_index(str(_find_faiss_file(sd)))
            meta = _load_meta(_find_meta_file(sd))
            _INDICES.append((sd.name, index))
            _METAS.append((sd.name, meta))
        except Exception:
            continue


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
            print(f"[cholesterol_retrieve] _embed attempt {attempt+1} failed: {e}. Retrying in {wait}s...")
            _time.sleep(wait)
    print(f"[cholesterol_retrieve] _embed failed after 5 attempts: {last_err}")
    return np.array([], dtype="float32")

def _keyword_search(query: str, k: int) -> List[Dict[str, Any]]:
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

    results: List[Dict[str, Any]] = []
    for (label, _), (_, meta) in zip(_INDICES, _METAS):
        for chunk in meta:
            text = (chunk.get("text") or chunk.get("content") or "").lower()
            hits = sum(1 for t in tokens if t in text)
            if hits == 0:
                continue
            score = hits / len(tokens)
            m = _extract(chunk)
            results.append({
                "text": (m["text"] or "")[:1500],
                "source": m["source"],
                "chunk_id": m["chunk_id"],
                "score": score,
                "index_label": label,
                "org": m["org"],
                "org_full": m["org_full"],
                "published_date": m["published_date"],
                "title": m["title"],
                "url": m["url"],
                "page_start": m["page_start"],
                "page_end": m["page_end"],
                "extra": m["extra"],
            })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:k]


@function_tool
def retrieve_cholesterol_knowledge(query: str, k: int = 6) -> List[Dict[str, Any]]:
    """
    Searches ALL cholesterol sub-indices (index/cholesterol/*)
    using Azure text-embedding-3-large to match the built FAISS indexes.
    Falls back to keyword search if the embedding API is unavailable.
    """
    global _LAST_RESULTS
    _lazy_load()

    import time as _time
    _time.sleep(0.3)  # throttle to avoid Azure rate-limit during batch evaluation
    qv = _embed(query)
    if qv.size == 0:
        print("[cholesterol_retrieve] Embedding failed — using keyword fallback.")
        _LAST_RESULTS = _keyword_search(query, k)
        return _LAST_RESULTS
    qv = qv.reshape(1, -1)

    merged: List[Dict[str, Any]] = []
    per_k = max(2, k // max(1, len(_INDICES)))

    for (label, index), (_, meta) in zip(_INDICES, _METAS):
        scores, idxs = index.search(qv, per_k)

        for score, i in zip(scores[0].tolist(), idxs[0].tolist()):
            if i < 0 or i >= len(meta):
                continue

            m = _extract(meta[i])
            merged.append({
                "text": (m["text"] or "")[:1500],
                "source": m["source"],
                "chunk_id": m["chunk_id"],
                "score": float(score),
                "index_label": label,
                "org": m["org"],
                "org_full": m["org_full"],
                "published_date": m["published_date"],
                "title": m["title"],
                "url": m["url"],
                "page_start": m["page_start"],
                "page_end": m["page_end"],
                "extra": m["extra"],
            })

    merged.sort(key=lambda x: x["score"], reverse=True)
    _LAST_RESULTS = merged[:k]
    return _LAST_RESULTS
