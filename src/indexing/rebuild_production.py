# src/indexing/rebuild_production.py
"""
Rebuild production FAISS indexes using Config B document-type-aware chunking.

Settings:
  guideline : 800 chars / 80 overlap
  review    : 1500 chars / 150 overlap
  overview  : 800 chars / 80 overlap
  pathway   : 800 chars / 80 overlap
  consensus : 1200 chars / 120 overlap

Reads document_type from data/metadata/sources.csv for every PDF.
Writes directly to index/{domain}/guidelines/ — overwrites production.

Usage:
  cd c:\\Users\\Hend\\OneDrive\\Desktop\\Capstone
  python src/indexing/rebuild_production.py
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import faiss
from openai import AzureOpenAI
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.indexing.build_index import (
    embed_with_azure,
    read_pdf_pages,
    split_into_paragraphs,
    chunk_paragraph_stream,
    load_sources_csv,
    save_jsonl,
    MIN_DOC_CHARS,
)

RAW_ROOT  = ROOT / "data" / "raw"
META_CSV  = ROOT / "data" / "metadata" / "sources.csv"
INDEX_ROOT = ROOT / "index"

DOMAINS = ["diabetes", "hypertension", "cholesterol"]

EXCLUDE_DIR_NAMES = {
    "others", "_others", "_background", "background", "_excluded", "excluded"
}

# Config B — confirmed by ablation study (MRR 0.9089 vs production 0.8917)
CONFIG_B: Dict[str, Tuple[int, int]] = {
    "guideline": (800,  80),
    "review":    (1500, 150),
    "overview":  (800,  80),
    "pathway":   (800,  80),
    "consensus": (1200, 120),
}


def embed_with_retry(
    texts: List[str],
    client: AzureOpenAI,
    deployment: str,
    max_retries: int = 5,
    base_wait: int = 30,
) -> np.ndarray:
    for attempt in range(max_retries):
        try:
            return embed_with_azure(texts, client, deployment)
        except Exception as exc:
            if attempt < max_retries - 1:
                wait = base_wait * (2 ** attempt)
                print(f"  [RETRY {attempt+1}/{max_retries}] {exc}")
                print(f"  Waiting {wait}s...")
                time.sleep(wait)
            else:
                raise


def find_pdfs(domain: str) -> List[Path]:
    domain_dir = RAW_ROOT / domain
    return sorted(
        p for p in domain_dir.rglob("*.pdf")
        if not any(part.lower() in EXCLUDE_DIR_NAMES for part in p.parts)
    )


def rebuild_domain(
    domain: str,
    sources_lookup: Dict,
    client: AzureOpenAI,
    deployment: str,
) -> None:
    out_dir = INDEX_ROOT / domain / "guidelines"
    out_dir.mkdir(parents=True, exist_ok=True)

    pdfs = find_pdfs(domain)
    print(f"\n  [{domain.upper()}]  {len(pdfs)} PDFs")

    all_texts: List[str] = []
    meta_rows: List[Dict] = []

    for pdf in pdfs:
        source_id  = pdf.stem
        org_folder = pdf.parent.name
        src_row    = sources_lookup.get((domain.lower(), source_id), {})

        doc_type = (src_row.get("document_type") or "").strip().lower()
        if not doc_type:
            doc_type = "overview"

        if doc_type in CONFIG_B:
            chunk_size, overlap = CONFIG_B[doc_type]
        else:
            chunk_size, overlap = CONFIG_B["overview"]
            print(f"    [WARN] Unknown doc_type '{doc_type}' for {source_id} "
                  f"— using overview (800/80)")

        pages    = read_pdf_pages(pdf)
        doc_text = "\n\n".join(t for _, t in pages).strip()
        if len(doc_text) < MIN_DOC_CHARS:
            print(f"    [SKIP] {pdf.name} — too little text")
            continue

        para_stream: List[Dict] = []
        for page_num, page_text in pages:
            for para in split_into_paragraphs(page_text):
                para_stream.append({"page": page_num, "text": para})

        chunks = chunk_paragraph_stream(para_stream, chunk_size, overlap)
        print(f"    {source_id:22s}  [{doc_type:10s}]  "
              f"{chunk_size}/{overlap}  → {len(chunks)} chunks")

        for i, ch in enumerate(chunks):
            all_texts.append(ch["text"])
            meta_rows.append({
                "domain":         domain,
                "source_id":      source_id,
                "org":            (src_row.get("org") or org_folder).strip(),
                "org_full":       (src_row.get("org_full") or "").strip(),
                "title":          (src_row.get("title") or "").strip(),
                "url":            (src_row.get("url") or "").strip(),
                "published_date": (src_row.get("published_date") or "").strip(),
                "accessed_date":  (src_row.get("accessed_date") or "").strip(),
                "document_type":  doc_type,
                "clinical_scope": (src_row.get("clinical_scope") or "").strip(),
                "doi":            (src_row.get("doi") or "").strip(),
                "chunk_id":       i,
                "chunk_uid":      f"{source_id}::chunk_{i}",
                "page_start":     ch["page_start"],
                "page_end":       ch["page_end"],
                "has_source_row": bool(src_row),
                "text":           ch["text"],
            })

    print(f"\n  [{domain.upper()}] Total: {len(all_texts)} chunks — embedding...")
    vecs = embed_with_retry(all_texts, client, deployment)

    # L2-normalise (IndexFlatIP == cosine similarity)
    faiss.normalize_L2(vecs)

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    faiss.write_index(index, str(out_dir / "index.faiss"))
    save_jsonl(meta_rows, out_dir / "meta.jsonl")
    print(f"  [{domain.upper()}] Saved → {out_dir}")


def main() -> None:
    load_dotenv()

    client = AzureOpenAI(
        api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
        azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT"),
        api_version=os.getenv("AZURE_EMBEDDING_API_VERSION"),
    )
    deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
    if not deployment:
        raise ValueError("Missing AZURE_EMBEDDING_DEPLOYMENT in .env")

    print("=" * 65)
    print("  REBUILDING PRODUCTION INDEXES — Config B")
    print("  guideline:800/80  review:1500/150  overview:800/80")
    print("  pathway:800/80    consensus:1200/120")
    print("=" * 65)

    sources_lookup = load_sources_csv(META_CSV)
    t_total = time.time()

    for domain in DOMAINS:
        t0 = time.time()
        rebuild_domain(domain, sources_lookup, client, deployment)
        print(f"  [{domain.upper()}] Done in {(time.time()-t0)/60:.1f} min")

    print(f"\n  All indexes rebuilt in {(time.time()-t_total)/60:.1f} min total")
    print("=" * 65)


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
