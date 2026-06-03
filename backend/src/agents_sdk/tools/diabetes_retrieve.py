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

def _project_root() -> Path:
    return Path(__file__).resolve().parents[4]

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


def _extract(meta_row: Dict[str, Any]) -> Tuple[str, str, str, str, str, str, str]:
    """Extract and clean text, source, chunk_id, and citation metadata from metadata."""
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
    published_date = str(meta_row.get("published_date") or "")
    title = str(meta_row.get("title") or "")
    url = str(meta_row.get("url") or "")
    
    # Clean all fields to ensure JSON safety
    text = clean_for_json(text)
    source = clean_for_json(source)
    chunk_id = clean_for_json(chunk_id)
    org = clean_for_json(org)
    published_date = clean_for_json(published_date)
    title = clean_for_json(title)
    url = clean_for_json(url)
    
    return text, source, chunk_id, org, published_date, title, url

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
def retrieve_diabetes_knowledge(query: str, k: int = 6) -> List[EvidenceChunk]:
    _lazy_load()
    if _EMBEDDING_CLIENT is None or not _INDICES or not _METAS:
        return []

    qv = _embed(query).reshape(1, -1)

    merged: List[EvidenceChunk] = []
    per_k = max(2, k // max(1, len(_INDICES)))

    for (label, index), (_, meta) in zip(_INDICES, _METAS):
        scores, idxs = index.search(qv, per_k)
        for score, i in zip(scores[0].tolist(), idxs[0].tolist()):
            if i < 0 or i >= len(meta):
                continue
            text, source, chunk_id, org, published_date, title, url = _extract(meta[i])
            merged.append(
                EvidenceChunk(
                    text=truncate_text(text or "", 900),
                    source=source,
                    chunk_id=chunk_id,
                    score=float(score),
                    index_label=label,
                    org=org,
                    published_date=published_date,
                    title=title,
                    url=url,
                )
            )

    merged.sort(key=lambda x: x.score, reverse=True)
    return merged[:k]
