# src/build_case_index.py
import os
import argparse
import json
from pathlib import Path
from typing import List, Dict

import numpy as np
import faiss
from openai import AzureOpenAI
from dotenv import load_dotenv

# -----------------------------
# Config
# -----------------------------
INDEX_ROOT = Path("index")
CASE_STUDIES_DIR = Path("data/processed/case_studies")

# -----------------------------
# Azure Embeddings
# -----------------------------
def embed_with_azure(texts: List[str], client: AzureOpenAI, deployment: str) -> np.ndarray:
    """
    Generate embeddings using Azure OpenAI text-embedding-3-large
    Returns: numpy array of shape (len(texts), 3072)
    """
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
# Helpers
# -----------------------------
def save_jsonl(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_case_studies(case_dir: Path) -> List[Dict]:
    """
    Load all case study text files from directory.
    
    Returns list of dicts with:
        - case_id
        - text (full narrative)
        - file_path
    """
    if not case_dir.exists():
        raise FileNotFoundError(f"Case studies directory not found: {case_dir.resolve()}")
    
    case_files = sorted(case_dir.glob("*.txt"))
    if not case_files:
        raise FileNotFoundError(f"No case study files found in {case_dir.resolve()}")
    
    cases = []
    for case_file in case_files:
        case_id = case_file.stem  # e.g., DM_2024_0001
        with case_file.open('r', encoding='utf-8') as f:
            text = f.read().strip()
        
        if text:
            cases.append({
                'case_id': case_id,
                'text': text,
                'file_path': case_file.as_posix()
            })
    
    return cases


def load_case_metadata(metadata_file: Path) -> Dict[str, Dict]:
    """
    Load case metadata JSON.
    Returns dict: case_id -> metadata
    """
    if not metadata_file.exists():
        print(f"WARNING: Metadata file not found: {metadata_file.resolve()}")
        return {}
    
    with metadata_file.open('r', encoding='utf-8') as f:
        metadata_list = json.load(f)
    
    # Convert list to dict keyed by case_id
    return {m['case_id']: m for m in metadata_list}


# -----------------------------
# Main
# -----------------------------
def main(domain: str, case_dir: Path = None):
    """
    Build FAISS index from generated case studies.
    
    Args:
        domain: Domain name (e.g., 'diabetes')
        case_dir: Directory containing case study text files
    """
    if case_dir is None:
        case_dir = CASE_STUDIES_DIR
    
    
    out_dir = INDEX_ROOT / domain / "cases"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Domain = {domain}")
    print(f"Case studies directory = {case_dir.resolve()}")

    # Load case studies
    cases = load_case_studies(case_dir)
    print(f"Case studies found: {len(cases)}")

    if not cases:
        raise RuntimeError("No case studies found. Run generate_case_studies.py first.")

    # Load metadata
    metadata_file = case_dir / "case_metadata.json"
    metadata_lookup = load_case_metadata(metadata_file)
    print(f"Metadata entries: {len(metadata_lookup)}")

    # Process cases into chunks
    all_chunks: List[str] = []
    meta_rows: List[Dict] = []

    for idx, case in enumerate(cases):
        case_id = case['case_id']
        text = case['text']
        
        # Get metadata for this case
        case_meta = metadata_lookup.get(case_id, {})
        
        # For case studies, each case is one chunk
        chunk_uid = f"{case_id}::chunk_0"
        
        all_chunks.append(text)
        
        # Build metadata compatible with ask_rag.py
        meta_rows.append({
            "domain": domain,
            "source_id": case_id,
            "org": "CASE",
            "org_full": "Clinical Case Study",
            "title": f"Case Study: {case_meta.get('category', 'Unknown')}",
            "url": "",
            "published_date": "2024",
            "accessed_date": "",
            "source_file": Path(case['file_path']).name,
            "source_path": case['file_path'],
            "chunk_id": 0,
            "chunk_uid": chunk_uid,
            "page_start": None,  # Not applicable for case studies
            "page_end": None,
            "has_source_row": True,
            "text": text,
            # Additional case-specific metadata
            "case_category": case_meta.get('category', ''),
            "patient_age": case_meta.get('age'),
            "patient_gender": case_meta.get('gender'),
            "has_diabetes": case_meta.get('has_diabetes'),
            "hba1c": case_meta.get('hba1c'),
            "bmi": case_meta.get('bmi')
        })

    print(f"Total case studies to embed: {len(all_chunks)}")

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

    print("Saved:", faiss_path.resolve())
    print("Saved:", meta_path.resolve())
    
    print(f"\nSuccessfully created embeddings for {len(all_chunks)} case studies!")
    print(f"\nCase distribution:")
    categories = {}
    for meta in meta_rows:
        cat = meta.get('case_category', 'Unknown')
        categories[cat] = categories.get(cat, 0) + 1
    for cat, count in sorted(categories.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {count}")
    
    print(f"\nTo query this index:")
    print(f"   Update ask_rag.py to support domain '{domain}_cases'")
    print(f"   Or modify the domain choices to include '{domain}_cases'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build FAISS index from generated case studies"
    )
    parser.add_argument(
        "--domain",
        default="diabetes",
        help="Domain name (default: diabetes)"
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=CASE_STUDIES_DIR,
        help=f"Directory containing case study files (default: {CASE_STUDIES_DIR})"
    )
    
    args = parser.parse_args()
    main(args.domain, args.case_dir)
