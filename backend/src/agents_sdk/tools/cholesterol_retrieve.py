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


def _project_root() -> Path:
    return Path(__file__).resolve().parents[4]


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
        "published_date": meta_row.get("published_date") or "",
        "title": meta_row.get("title") or "",
        "url": meta_row.get("url") or "",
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
    response = _EMBEDDING_CLIENT.embeddings.create(
        input=[q],
        model=_EMBEDDING_DEPLOYMENT,
    )
    v = np.array(response.data[0].embedding, dtype="float32")
    norm = np.linalg.norm(v)
    if norm > 0:
        v = v / norm
    return v


@function_tool
def retrieve_cholesterol_knowledge(query: str, k: int = 6) -> List[Dict[str, Any]]:
    """
    Searches ALL cholesterol sub-indices (index/cholesterol/*)
    using Azure text-embedding-3-large to match the built FAISS indexes.
    """
    _lazy_load()

    qv = _embed(query).reshape(1, -1)

    merged: List[Dict[str, Any]] = []
    per_k = max(2, k // max(1, len(_INDICES)))

    for (label, index), (_, meta) in zip(_INDICES, _METAS):
        scores, idxs = index.search(qv, per_k)

        for score, i in zip(scores[0].tolist(), idxs[0].tolist()):
            if i < 0 or i >= len(meta):
                continue

            m = _extract(meta[i])
            merged.append({
                "text": (m["text"] or "")[:900],
                "source": m["source"],
                "chunk_id": m["chunk_id"],
                "score": float(score),
                "index_label": label,
                "org": m["org"],
                "published_date": m["published_date"],
                "title": m["title"],
                "url": m["url"],
                "extra": m["extra"],
            })

    merged.sort(key=lambda x: x["score"], reverse=True)
    return merged[:k]
