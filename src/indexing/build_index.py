# src/build_index.py
import sys
import os
import argparse
import csv
import json
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import fitz  # PyMuPDF
import faiss
from openai import AzureOpenAI
from dotenv import load_dotenv

# Fix Windows console encoding for emoji support
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# -----------------------------
# Azure Embeddings
# -----------------------------
def embed_with_azure(texts: List[str], client: AzureOpenAI, deployment: str) -> np.ndarray:
    """
    Generate embeddings using Azure OpenAI text-embedding-3-large
    Returns: numpy array of shape (len(texts), 3072)
    """
    # Azure API has a limit - batch if needed
    batch_size = 100
    all_embeddings = []
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        response = client.embeddings.create(
            input=batch,
            model=deployment
        )
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)
    
    return np.array(all_embeddings, dtype=np.float32)


# -----------------------------
# PDF Processing
# -----------------------------
CHUNK_SIZE = 1200          # target chunk size (characters)
OVERLAP = 200              # overlap between chunks (characters)
MIN_DOC_CHARS = 400        # skip PDFs with too little extracted text (likely scanned/empty)

RAW_ROOT = Path("data/raw")
META_CSV = Path("data/metadata/sources.csv")
INDEX_ROOT = Path("index")

# folders we don't want to embed (background, duplicates, etc.)
EXCLUDE_DIR_NAMES = {"others", "_others", "_background", "background", "_excluded", "excluded"}


# -----------------------------
# Helpers
# -----------------------------
def clean_text(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\x00", " ")
    # Normalize whitespace a bit
    s = "\n".join(line.rstrip() for line in s.splitlines())
    return s.strip()


def read_pdf_pages(pdf_path: Path) -> List[Tuple[int, str]]:
    """
    Returns: list of (page_number_1based, page_text)
    """
    pages: List[Tuple[int, str]] = []
    doc = fitz.open(pdf_path)
    try:
        for i in range(doc.page_count):
            page = doc.load_page(i)
            text = clean_text(page.get_text("text"))
            if text:
                pages.append((i + 1, text))
    finally:
        doc.close()
    return pages


def split_into_paragraphs(text: str) -> List[str]:
    """
    Split text into paragraphs using blank lines.
    Falls back to grouping lines if the PDF doesn't use blank lines.
    """
    if not text:
        return []
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paras) <= 1:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        paras = []
        buf = []
        for ln in lines:
            buf.append(ln)
            if len(" ".join(buf)) >= 250:
                paras.append(" ".join(buf))
                buf = []
        if buf:
            paras.append(" ".join(buf))
    return paras


def is_table_like(lines: List[str]) -> bool:
    """
    Detect if consecutive lines look like a table.
    Tables have: consistent tabs, vertical alignment, or many short lines with numbers.
    """
    if len(lines) < 3:
        return False
    
    # Check for tab-separated content
    tab_count = sum(1 for ln in lines if '\t' in ln)
    if tab_count >= len(lines) * 0.5:  # 50%+ have tabs
        return True
    
    # Check for consistent column-like structure (many short lines)
    short_lines = sum(1 for ln in lines if len(ln) < 80 and ln.strip())
    if short_lines >= len(lines) * 0.7 and len(lines) >= 5:
        # Check if lines have numbers (common in tables)
        has_numbers = sum(1 for ln in lines if any(c.isdigit() for c in ln))
        if has_numbers >= len(lines) * 0.5:
            return True
    
    return False


def is_section_header(line: str) -> bool:
    """
    Detect if a line is likely a section header.
    Headers are: all uppercase, start with numbers (1., 2.1, etc.), or short and end with colon.
    """
    line = line.strip()
    if not line or len(line) > 100:  # Headers are usually short
        return False
    
    # All caps (at least 70% uppercase letters)
    alpha_chars = [c for c in line if c.isalpha()]
    if alpha_chars and sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars) >= 0.7:
        return True
    
    # Numbered sections: "1.", "2.1", "3.1.2", etc.
    import re
    if re.match(r'^\d+(\.\d+)*\.?\s+[A-Z]', line):
        return True
    
    # Short line ending with colon (common header pattern)
    if len(line) < 60 and line.endswith(':'):
        return True
    
    return False


def get_adaptive_chunk_size(document_type: str) -> tuple:
    """
    Return (chunk_size, overlap) based on document type.
    Guidelines are dense → smaller chunks.
    Reviews are narrative → larger chunks.
    """
    doc_type = document_type.lower() if document_type else ""
    
    if doc_type in ["guideline", "pathway"]:
        return (1000, 150)  # Smaller for dense content
    elif doc_type == "review":
        return (1500, 250)  # Larger for narrative
    else:
        return (1200, 200)  # Default (overview, consensus)


def chunk_paragraph_stream(
    para_stream: List[Dict],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP
) -> List[Dict]:
    """
    para_stream: list of {"page": int, "text": str}
    Returns chunks with page ranges:
      {"text": ..., "page_start": ..., "page_end": ...}
    Packs paragraphs into ~chunk_size. Overlap preserved by keeping trailing paragraphs
    close to overlap character budget.
    """
    chunks: List[Dict] = []
    i = 0

    while i < len(para_stream):
        cur_parts = []
        page_start = para_stream[i]["page"]
        page_end = para_stream[i]["page"]
        cur_len = 0

        j = i
        while j < len(para_stream):
            p = para_stream[j]["text"]
            add_len = len(p) + (2 if cur_parts else 0)
            if cur_len + add_len > chunk_size and cur_parts:
                break
            cur_parts.append(p)
            cur_len += add_len
            page_end = para_stream[j]["page"]
            j += 1

        text = "\n\n".join(cur_parts).strip()
        if text:
            chunks.append({"text": text, "page_start": page_start, "page_end": page_end})

        if j >= len(para_stream):
            break

        # Overlap: keep enough trailing paragraphs to approximate overlap chars
        if overlap <= 0:
            i = j
            continue

        keep_chars = 0
        k = j - 1
        while k > i and keep_chars < overlap:
            keep_chars += len(para_stream[k]["text"]) + 2
            k -= 1

        i = max(i + 1, k)  # ensure progress

    return chunks


def save_jsonl(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_sources_csv(path: Path) -> Dict[Tuple[str, str], Dict]:
    """
    Returns dict: (domain, source_id) -> row dict
    This prevents collisions when one sources.csv contains multiple domains.
    """
    if not path.exists():
        print(f"[WARNING] sources.csv not found at {path.resolve()} (indexing will still work).")
        return {}

    sources: Dict[Tuple[str, str], Dict] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = (row.get("source_id") or "").strip()
            dom = (row.get("domain") or "").strip().lower()
            if sid and dom:
                sources[(dom, sid)] = row
    return sources


def is_excluded(pdf_path: Path) -> bool:
    parts = {p.lower() for p in pdf_path.parts}
    return any(ex in parts for ex in EXCLUDE_DIR_NAMES)


def find_pdfs(domain: str) -> List[Path]:
    domain_dir = RAW_ROOT / domain
    if not domain_dir.exists():
        raise FileNotFoundError(f"Domain folder not found: {domain_dir.resolve()}")

    pdfs = []
    for p in domain_dir.rglob("*.pdf"):
        if not is_excluded(p):
            pdfs.append(p)
    return sorted(pdfs)


# -----------------------------
# Main
# -----------------------------
def main(domain: str):
    out_dir = INDEX_ROOT / domain / "guidelines"
    out_dir.mkdir(parents=True, exist_ok=True)

    sources_lookup = load_sources_csv(META_CSV)
    pdfs = find_pdfs(domain)

    print(f"Domain = {domain}")
    print(f"PDFs found (excluding background folders): {len(pdfs)}")
    for p in pdfs[:10]:
        print(" -", p.as_posix())

    if not pdfs:
        raise FileNotFoundError("No PDFs found after excluding background folders.")

    all_chunks: List[str] = []
    meta_rows: List[Dict] = []

    skipped_empty = []
    missing_in_csv = []

    for pdf in pdfs:
        source_id = pdf.stem  # e.g., ADA_DIA_003
        org_folder = pdf.parent.name  # e.g., ADA / CDC / WHO / MDPI

        # [OK] look up by (domain, source_id) to avoid collisions in a shared sources.csv
        src_row = sources_lookup.get((domain.lower(), source_id), {})
        has_source_row = bool(src_row)

        if not has_source_row:
            missing_in_csv.append(source_id)

        title = (src_row.get("title") or "").strip()
        url = (src_row.get("url") or "").strip()
        published_date = (src_row.get("published_date") or "").strip()
        accessed_date = (src_row.get("accessed_date") or "").strip()

        org = (src_row.get("org") or org_folder).strip()
        org_full = (src_row.get("org_full") or "").strip()
        
        # NEW: Enhanced metadata fields
        document_type = (src_row.get("document_type") or "").strip()
        clinical_scope = (src_row.get("clinical_scope") or "").strip()
        doi = (src_row.get("doi") or "").strip()

        pages = read_pdf_pages(pdf)
        doc_text = "\n\n".join(t for _, t in pages).strip()

        if len(doc_text) < MIN_DOC_CHARS:
            skipped_empty.append(pdf.name)
            print(f"[WARNING] Skipping (too little extracted text; possibly scanned): {pdf.name}")
            continue

        # Build paragraph stream with page info
        para_stream: List[Dict] = []
        for page_num, page_text in pages:
            for para in split_into_paragraphs(page_text):
                para_stream.append({"page": page_num, "text": para})

        # Use adaptive chunk sizing based on document type
        adaptive_chunk_size, adaptive_overlap = get_adaptive_chunk_size(document_type)
        chunks = chunk_paragraph_stream(para_stream, adaptive_chunk_size, adaptive_overlap)
        print(f"[OK] {pdf.name}: {len(chunks)} chunks (size={adaptive_chunk_size}, type={document_type or 'default'})")

        for i, ch in enumerate(chunks):
            chunk_uid = f"{source_id}::chunk_{i}"
            text = ch["text"]

            all_chunks.append(text)
            meta_rows.append({
                "domain": domain,
                "source_id": source_id,
                "org": org,               # short (WHO/ADA/CDC)
                "org_full": org_full,     # full name for references
                "title": title,
                "url": url,
                "published_date": published_date,
                "accessed_date": accessed_date,
                "source_file": pdf.name,
                "source_path": pdf.as_posix(),
                "chunk_id": i,
                "chunk_uid": chunk_uid,
                "page_start": ch["page_start"],
                "page_end": ch["page_end"],
                "has_source_row": has_source_row,
                # NEW: Enhanced metadata
                "document_type": document_type,
                "clinical_scope": clinical_scope,
                "doi": doi,
                "text": text
            })

    print(f"Total chunks: {len(all_chunks)}")
    if not all_chunks:
        raise RuntimeError("No chunks produced. PDFs may be scanned/empty or extraction failed.")

    # Load Azure credentials
    load_dotenv()
    embedding_client = AzureOpenAI(
        api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
        azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT"),
        api_version=os.getenv("AZURE_EMBEDDING_API_VERSION")
    )
    deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
    
    print(f"Embedding with Azure {deployment}...")
    vecs = embed_with_azure(all_chunks, embedding_client, deployment)

    print("Building FAISS index...")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    faiss_path = out_dir / "index.faiss"
    meta_path = out_dir / "meta.jsonl"

    faiss.write_index(index, str(faiss_path))
    save_jsonl(meta_rows, meta_path)

    print("[OK] Saved:", faiss_path.resolve())
    print("[OK] Saved:", meta_path.resolve())

    if skipped_empty:
        print("\n[WARNING] Skipped PDFs (too little extracted text; possibly scanned):")
        for name in skipped_empty:
            print(" -", name)

    missing_unique = sorted(set(missing_in_csv))
    if missing_unique:
        print("\n[WARNING] These PDFs are not in sources.csv for this domain (add them for perfect citations):")
        for sid in missing_unique:
            print(" -", sid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["diabetes", "hypertension", "cholesterol"])
    args = parser.parse_args()
    main(args.domain)
