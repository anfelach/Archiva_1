# tests/evaluate_chunk_overlap.py
"""
Document-Type-Aware Chunk Size × Overlap Ablation Study
========================================================
Tests 5 configurations (A-E) where each PDF is chunked according to its
document_type read from data/metadata/sources.csv.

Document types present:
  guideline (12 docs)  review (5 docs)  overview (3 docs)
  pathway   (2 docs)   consensus (1 doc)

Config A = current production settings.
Threshold for "better": MRR > 0.8639, Hit@5 >= 93.3%, no domain R@1 < 75%.

Outputs:
  tests/chunk_overlap_results.csv
  tests/chunk_overlap_heatmap.png

Usage:
  cd c:\\Users\\Hend\\OneDrive\\Desktop\\Capstone
  python tests/evaluate_chunk_overlap.py
"""

import os
import sys
import csv
import gc
import json
import shutil
import stat
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from openai import AzureOpenAI
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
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
from tests.evaluate_retrieval import (
    TEST_QUESTIONS,
    recall_at_k,
    reciprocal_rank,
)

RAW_ROOT        = ROOT / "data" / "raw"
META_CSV        = ROOT / "data" / "metadata" / "sources.csv"
TEMP_INDEX_ROOT = ROOT / "index" / "temp"
RESULTS_CSV     = Path(__file__).resolve().parent / "chunk_overlap_results.csv"
HEATMAP_PNG     = Path(__file__).resolve().parent / "chunk_overlap_heatmap.png"

DOMAINS = ["diabetes", "hypertension", "cholesterol"]

EXCLUDE_DIR_NAMES = {
    "others", "_others", "_background", "background", "_excluded", "excluded"
}

# ---------------------------------------------------------------------------
# Configurations  (chunk_size, overlap) per document type
# ---------------------------------------------------------------------------
# Key order: guideline, review, overview, pathway, consensus
CONFIGURATIONS: Dict[str, Dict[str, Tuple[int, int]]] = {
    "A": {   # current production
        "guideline": (1000, 150),
        "review":    (1500, 250),
        "overview":  (1200, 200),
        "pathway":   (1200, 200),
        "consensus": (1200, 200),
    },
    "B": {
        "guideline": (800,  80),
        "review":    (1500, 150),
        "overview":  (800,  80),
        "pathway":   (900,  90),
        "consensus": (1200, 120),
    },
    "C": {
        "guideline": (800,  80),
        "review":    (1200, 120),
        "overview":  (700,  70),
        "pathway":   (800,  80),
        "consensus": (1200, 120),
    },
    "D": {
        "guideline": (900,  90),
        "review":    (1500, 150),
        "overview":  (800,  80),
        "pathway":   (900,  90),
        "consensus": (1300, 130),
    },
    "E": {
        "guideline": (800,  80),
        "review":    (1500, 150),
        "overview":  (1000, 100),
        "pathway":   (1000, 100),
        "consensus": (1500, 150),
    },
    "F": {   # uniform 800/80 across all types — tests very small review chunks
        "guideline": (800, 80),
        "review":    (800, 80),
        "overview":  (800, 80),
        "pathway":   (800, 80),
        "consensus": (800, 80),
    },
    "G": {   # 800/80 guidelines, moderate 1000/100 for reviews and consensus
        "guideline": (800,  80),
        "review":    (1000, 100),
        "overview":  (800,  80),
        "pathway":   (900,  90),
        "consensus": (1000, 100),
    },
}

PRODUCTION_CONFIG     = "A"
PRODUCTION_MRR        = 0.8639   # from user-verified baseline
PRODUCTION_HIT_RATE   = 0.9333   # 93.3%
DOMAIN_R1_FLOOR       = 0.75     # no domain may drop below 75% R@1

CSV_HEADERS = [
    "config",
    "guideline_size",  "guideline_overlap",
    "review_size",     "review_overlap",
    "overview_size",   "overview_overlap",
    "pathway_size",    "pathway_overlap",
    "consensus_size",  "consensus_overlap",
    "diabetes_r1",     "diabetes_r3",  "diabetes_hit5",  "diabetes_mrr",
    "hypertension_r1", "hypertension_r3", "hypertension_hit5", "hypertension_mrr",
    "cholesterol_r1",  "cholesterol_r3",  "cholesterol_hit5",  "cholesterol_mrr",
    "overall_r1",      "overall_r3",   "overall_hit5",   "overall_mrr",
    "is_production",
]

# ---------------------------------------------------------------------------
# Azure helpers
# ---------------------------------------------------------------------------

def embed_with_retry(
    texts: List[str],
    client: AzureOpenAI,
    deployment: str,
    max_retries: int = 4,
    base_wait: int = 30,
) -> np.ndarray:
    """Embed with exponential-backoff retry on rate-limit / transient errors."""
    for attempt in range(max_retries):
        try:
            return embed_with_azure(texts, client, deployment)
        except Exception as exc:
            if attempt < max_retries - 1:
                wait = base_wait * (2 ** attempt)
                print(f"  [RETRY {attempt+1}/{max_retries}] {exc}")
                print(f"  Waiting {wait}s before retry...")
                time.sleep(wait)
            else:
                raise


def precompute_query_embeddings(
    client: AzureOpenAI, deployment: str
) -> np.ndarray:
    """
    Batch-embed all 60 test queries in one API call.
    Returns normalised float32 array of shape (60, 3072).
    Reused across all configs — no extra API calls during evaluation.
    """
    queries = [q["query"] for q in TEST_QUESTIONS]
    print(f"\n  Pre-embedding {len(queries)} queries (single API call)...")
    for attempt in range(4):
        try:
            resp = client.embeddings.create(input=queries, model=deployment)
            break
        except Exception as exc:
            if attempt < 3:
                wait = 30 * (2 ** attempt)
                print(f"  [RETRY] {exc}. Waiting {wait}s...")
                time.sleep(wait)
            else:
                raise
    vecs = np.array([item.embedding for item in resp.data], dtype=np.float32)
    faiss.normalize_L2(vecs)
    print(f"  Query embeddings cached — shape: {vecs.shape}\n")
    return vecs


# ---------------------------------------------------------------------------
# Temp index management
# ---------------------------------------------------------------------------

def find_guideline_pdfs(domain: str) -> List[Path]:
    domain_dir = RAW_ROOT / domain
    if not domain_dir.exists():
        raise FileNotFoundError(f"Domain folder not found: {domain_dir}")
    return sorted(
        p for p in domain_dir.rglob("*.pdf")
        if not any(part.lower() in EXCLUDE_DIR_NAMES for part in p.parts)
    )


def build_temp_index(
    domain: str,
    config_label: str,
    doc_type_settings: Dict[str, Tuple[int, int]],
    sources_lookup: Dict,
    client: AzureOpenAI,
    deployment: str,
) -> Tuple[int, Dict[str, int]]:
    """
    Re-chunk all guideline PDFs for *domain* using per-document-type settings
    from doc_type_settings.  Builds a temp FAISS IndexFlatIP with L2-normalised
    vectors at:
      index/temp/config_{label}/{domain}/guidelines/

    Returns (total_chunks, {doc_type: chunk_count}).
    """
    temp_dir = TEMP_INDEX_ROOT / f"config_{config_label}" / domain / "guidelines"
    temp_dir.mkdir(parents=True, exist_ok=True)

    pdfs = find_guideline_pdfs(domain)
    all_texts: List[str] = []
    meta_rows: List[Dict] = []
    type_chunk_counts: Dict[str, int] = {}

    for pdf in pdfs:
        source_id  = pdf.stem
        org_folder = pdf.parent.name
        src_row    = sources_lookup.get((domain.lower(), source_id), {})

        # Read document type from sources.csv
        doc_type = (src_row.get("document_type") or "").strip().lower()
        if not doc_type:
            doc_type = "overview"  # fallback to default

        # Resolve settings: look for exact match, else fall back to "overview"
        if doc_type in doc_type_settings:
            chunk_size, overlap = doc_type_settings[doc_type]
        else:
            chunk_size, overlap = doc_type_settings.get("overview", (1200, 200))
            print(f"    [WARN] Unknown doc_type '{doc_type}' for {source_id} — "
                  f"using overview defaults ({chunk_size}/{overlap})")

        pages    = read_pdf_pages(pdf)
        doc_text = "\n\n".join(t for _, t in pages).strip()
        if len(doc_text) < MIN_DOC_CHARS:
            print(f"    [SKIP] {pdf.name} — too little text (possibly scanned)")
            continue

        para_stream: List[Dict] = []
        for page_num, page_text in pages:
            for para in split_into_paragraphs(page_text):
                para_stream.append({"page": page_num, "text": para})

        chunks = chunk_paragraph_stream(para_stream, chunk_size, overlap)
        n = len(chunks)
        type_chunk_counts[doc_type] = type_chunk_counts.get(doc_type, 0) + n
        print(f"    {source_id:20s}  [{doc_type:10s}]  "
              f"size={chunk_size:4d} ovlp={overlap:3d}  → {n} chunks")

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
                "document_type":  doc_type,
                "chunk_id":       i,
                "chunk_uid":      f"{source_id}::chunk_{i}",
                "page_start":     ch["page_start"],
                "page_end":       ch["page_end"],
                "text":           ch["text"],
            })

    if not all_texts:
        raise RuntimeError(
            f"No chunks produced for domain={domain}, config={config_label}"
        )

    # Embed + L2-normalise + FAISS IndexFlatIP
    vecs = embed_with_retry(all_texts, client, deployment)
    faiss.normalize_L2(vecs)

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    faiss.write_index(index, str(temp_dir / "index.faiss"))
    save_jsonl(meta_rows, temp_dir / "meta.jsonl")

    return len(all_texts), type_chunk_counts


def load_temp_index(domain: str, config_label: str) -> Tuple:
    temp_dir = (
        TEMP_INDEX_ROOT / f"config_{config_label}" / domain / "guidelines"
    )
    idx = faiss.read_index(str(temp_dir / "index.faiss"))
    with (temp_dir / "meta.jsonl").open("r", encoding="utf-8") as f:
        meta_rows = [json.loads(line) for line in f]
    return idx, meta_rows


def cleanup_temp_config(config_label: str) -> None:
    """
    Delete all temp indexes for a config label.
    Retries with chmod to handle Windows / OneDrive file locks.
    """
    gc.collect()  # release any lingering FAISS handles

    temp_dir = TEMP_INDEX_ROOT / f"config_{config_label}"
    if not temp_dir.exists():
        return

    def _force(func, path, exc_info):
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        except Exception:
            pass

    for _ in range(5):
        try:
            shutil.rmtree(temp_dir, onerror=_force)
            if not temp_dir.exists():
                return
        except Exception:
            pass
        time.sleep(2)

    if temp_dir.exists():
        print(f"  [WARNING] Could not fully remove temp dir: {temp_dir}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_config(
    config_label: str,
    query_embeddings: np.ndarray,
) -> Dict:
    """
    Run 60-question benchmark against pre-built temp indexes for config_label.
    No extra API calls — uses cached, normalised query embeddings.
    """
    index_cache: Dict[str, Tuple] = {}
    all_results: List[Dict] = []

    for i, q in enumerate(TEST_QUESTIONS):
        domain = q["domain"]
        if domain not in index_cache:
            index_cache[domain] = load_temp_index(domain, config_label)

        idx, meta_rows = index_cache[domain]
        qv = query_embeddings[i : i + 1]   # (1, 3072), already normalised
        scores, ids = idx.search(qv, 5)

        retrieved = []
        for rank, (score, doc_id) in enumerate(zip(scores[0], ids[0]), start=1):
            if doc_id == -1:
                continue
            r = dict(meta_rows[doc_id])
            r["_score"] = float(score)
            r["_rank"]  = rank
            retrieved.append(r)

        expected = q["expected_source_ids"]
        all_results.append({
            "domain":          domain,
            "recall_at_1":     recall_at_k(retrieved, expected, 1),
            "recall_at_3":     recall_at_k(retrieved, expected, 3),
            "recall_at_5":     recall_at_k(retrieved, expected, 5),
            "reciprocal_rank": reciprocal_rank(retrieved, expected),
        })

    settings = CONFIGURATIONS[config_label]
    row: Dict = {
        "config":             config_label,
        "guideline_size":     settings["guideline"][0],
        "guideline_overlap":  settings["guideline"][1],
        "review_size":        settings["review"][0],
        "review_overlap":     settings["review"][1],
        "overview_size":      settings["overview"][0],
        "overview_overlap":   settings["overview"][1],
        "pathway_size":       settings["pathway"][0],
        "pathway_overlap":    settings["pathway"][1],
        "consensus_size":     settings["consensus"][0],
        "consensus_overlap":  settings["consensus"][1],
        "is_production":      config_label == PRODUCTION_CONFIG,
    }

    for domain in DOMAINS:
        d_res = [r for r in all_results if r["domain"] == domain]
        n     = len(d_res) or 1
        row[f"{domain}_r1"]   = round(sum(r["recall_at_1"]     for r in d_res) / n, 4)
        row[f"{domain}_r3"]   = round(sum(r["recall_at_3"]     for r in d_res) / n, 4)
        row[f"{domain}_hit5"] = round(sum(r["recall_at_5"]     for r in d_res) / n, 4)
        row[f"{domain}_mrr"]  = round(sum(r["reciprocal_rank"] for r in d_res) / n, 4)

    n_total = len(all_results)
    row["overall_r1"]   = round(sum(r["recall_at_1"]     for r in all_results) / n_total, 4)
    row["overall_r3"]   = round(sum(r["recall_at_3"]     for r in all_results) / n_total, 4)
    row["overall_hit5"] = round(sum(r["recall_at_5"]     for r in all_results) / n_total, 4)
    row["overall_mrr"]  = round(sum(r["reciprocal_rank"] for r in all_results) / n_total, 4)

    return row


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_config_header(
    idx: int, total: int, label: str, start_time: float
) -> None:
    elapsed  = time.time() - start_time
    prod_tag = "  ← current production" if label == PRODUCTION_CONFIG else ""
    print(f"\n{'='*65}")
    print(f"  CONFIG {label} ({idx}/{total}){prod_tag}")
    if idx > 1:
        avg = elapsed / (idx - 1)
        rem = avg * (total - idx + 1)
        m, s = divmod(int(rem), 60)
        print(f"  Elapsed: {elapsed/60:.1f} min  |  Est. remaining: {m}m {s}s")

    cfg = CONFIGURATIONS[label]
    print(f"  Settings:")
    for dtype, (size, ovlp) in cfg.items():
        print(f"    {dtype:10s}  {size:4d} chars / {ovlp:3d} overlap")
    print(f"{'='*65}")


def print_summary_table(results: List[Dict]) -> None:
    ranked = sorted(results, key=lambda r: r["overall_mrr"], reverse=True)
    best   = ranked[0]["overall_mrr"]

    print(f"\n{'='*80}")
    print("  ABLATION SUMMARY — Ranked by Overall MRR")
    print(f"  Production baseline (Config A): MRR {PRODUCTION_MRR:.4f}  Hit@5 {PRODUCTION_HIT_RATE*100:.1f}%")
    print(f"{'='*80}")
    print(f"  {'Cfg':>3}  {'D-R@1':>6} {'H-R@1':>6} {'C-R@1':>6}  "
          f"{'Ovr-R@1':>7}  {'Ovr-MRR':>8}  {'Hit@5':>5}  Notes")
    print(f"  {'-'*72}")
    for r in ranked:
        tags = []
        if r["is_production"]:
            tags.append("◄ production")
        if r["overall_mrr"] == best:
            tags.append("★ best")
        print(
            f"  {r['config']:>3}  "
            f"{r['diabetes_r1']*100:>5.1f}% "
            f"{r['hypertension_r1']*100:>5.1f}% "
            f"{r['cholesterol_r1']*100:>5.1f}%  "
            f"{r['overall_r1']*100:>6.1f}%  "
            f"{r['overall_mrr']:>8.4f}  "
            f"{r['overall_hit5']*100:>5.1f}%  "
            + "  ".join(tags)
        )
    print(f"{'='*80}\n")


# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------

def generate_heatmap(results: List[Dict]) -> None:
    """
    Rows    = configs A-E
    Columns = Diabetes R@1, Hypertension R@1, Cholesterol R@1, Overall MRR
    Color scale = white→dark-blue, normalised per column independently.
    Red border  = Config A (production).
    Gold star   = best-MRR config.
    """
    config_labels = [r["config"] for r in results]
    metrics = [
        ("diabetes_r1",     "Diabetes R@1"),
        ("hypertension_r1", "Hypertension R@1"),
        ("cholesterol_r1",  "Cholesterol R@1"),
        ("overall_mrr",     "Overall MRR"),
    ]

    n_rows = len(results)
    n_cols = len(metrics)

    # Build data matrix
    data = np.zeros((n_rows, n_cols))
    for ri, r in enumerate(results):
        for ci, (key, _) in enumerate(metrics):
            data[ri, ci] = r[key]

    # Per-column normalisation to [0, 1] for colouring
    norm_data = np.zeros_like(data)
    for ci in range(n_cols):
        col = data[:, ci]
        lo, hi = col.min(), col.max()
        norm_data[:, ci] = (col - lo) / (hi - lo) if hi > lo else np.full_like(col, 0.5)

    # Which row is production / best
    prod_row = next((i for i, r in enumerate(results) if r["is_production"]), None)
    best_row = int(np.argmax(data[:, -1]))   # highest Overall MRR

    cmap = plt.cm.Blues

    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor="white")
    ax.set_facecolor("white")
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(-0.5, n_rows - 0.5)
    ax.invert_yaxis()

    cell_w, cell_h = 1.0, 1.0

    for ri in range(n_rows):
        for ci in range(n_cols):
            color = cmap(0.15 + norm_data[ri, ci] * 0.85)
            rect  = plt.Rectangle(
                (ci - 0.5, ri - 0.5), cell_w, cell_h,
                color=color, zorder=1,
            )
            ax.add_patch(rect)

            val        = data[ri, ci]
            is_pct     = ci < 3
            text       = f"{val*100:.1f}%" if is_pct else f"{val:.4f}"
            text_color = "white" if norm_data[ri, ci] > 0.6 else "black"
            ax.text(
                ci, ri, text,
                ha="center", va="center",
                fontsize=11, fontweight="bold", color=text_color, zorder=3,
            )

    # Red border on production row
    if prod_row is not None:
        for ci in range(n_cols):
            rect = plt.Rectangle(
                (ci - 0.5, prod_row - 0.5), cell_w, cell_h,
                linewidth=3, edgecolor="red", facecolor="none", zorder=4,
            )
            ax.add_patch(rect)

    # Gold star on best-MRR row (last column cell)
    ax.text(
        n_cols - 1, best_row - 0.28, "★",
        ha="center", va="center",
        fontsize=18, color="gold", fontweight="bold", zorder=5,
    )

    # Axes labels
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([m[1] for m in metrics], fontsize=11)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(
        [f"Config {r['config']}" + (" (production)" if r["is_production"] else "")
         for r in results],
        fontsize=11,
    )
    ax.tick_params(axis="x", bottom=False, top=True, labelbottom=False, labeltop=True)
    ax.xaxis.set_label_position("top")

    ax.set_title(
        "Document-Type-Aware Chunking Ablation — SynergisticAI RAG System\n"
        "60-question benchmark · per-column colour scale",
        fontsize=12, pad=30,
    )

    # Legend
    prod_patch = mpatches.Patch(
        edgecolor="red", facecolor="none", linewidth=2,
        label="Current production (Config A)",
    )
    star_patch = mpatches.Patch(
        facecolor="gold", linewidth=0, label="Best Overall MRR",
    )
    ax.legend(
        handles=[prod_patch, star_patch],
        loc="lower right", fontsize=9,
        framealpha=0.9, borderpad=0.7,
    )

    plt.tight_layout()
    fig.savefig(str(HEATMAP_PNG), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Heatmap saved to: {HEATMAP_PNG}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_experiment() -> None:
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
    print("  DOCUMENT-TYPE-AWARE CHUNK ABLATION STUDY")
    print(f"  {len(CONFIGURATIONS)} configs × {len(DOMAINS)} domains × {len(TEST_QUESTIONS)} questions")
    print(f"  Production config: A  |  Baseline MRR: {PRODUCTION_MRR:.4f}")
    print("=" * 65)

    # Load sources lookup once (shared across all configs and domains)
    sources_lookup = load_sources_csv(META_CSV)

    # Pre-embed all 60 queries once  (saves 4 × 60 = 240 API calls)
    query_embeddings = precompute_query_embeddings(client, deployment)

    # ── Resume: load any configs already saved in CSV ────────────────────────
    csv_rows: List[Dict] = []
    completed_labels: set = set()
    if RESULTS_CSV.exists():
        try:
            with RESULTS_CSV.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("config") in CONFIGURATIONS:
                        # Cast numeric fields back to float/int
                        for k, v in row.items():
                            try:
                                row[k] = float(v)
                            except (ValueError, TypeError):
                                pass
                        if "config" in row:
                            row["config"] = str(int(row["config"])) if str(row["config"]).isdigit() else row["config"]
                        row["is_production"] = str(row.get("is_production", "")).strip() == "True"
                        csv_rows.append(row)
                        completed_labels.add(row["config"])
            if completed_labels:
                print(f"  Resuming — already completed: {sorted(completed_labels)}")
                print(f"  Skipping and running only: "
                      f"{[k for k in CONFIGURATIONS if k not in completed_labels]}\n")
        except Exception:
            csv_rows = []
            completed_labels = set()

    experiment_start = time.time()

    for ci, config_label in enumerate(CONFIGURATIONS.keys(), start=1):
        if config_label in completed_labels:
            print(f"  [SKIP] Config {config_label} — already in CSV.")
            continue
        print_config_header(ci, len(CONFIGURATIONS), config_label, experiment_start)
        settings = CONFIGURATIONS[config_label]
        failed = False

        # Build temp indexes for all domains
        for domain in DOMAINS:
            print(f"\n  [{domain.upper()}]")
            try:
                t0 = time.time()
                n_total, type_counts = build_temp_index(
                    domain, config_label, settings, sources_lookup, client, deployment
                )
                elapsed = time.time() - t0
                print(f"  [{domain.upper()}] Total: {n_total} chunks  ({elapsed:.1f}s)")
                for dt, cnt in type_counts.items():
                    print(f"    {dt:10s}  {cnt} chunks")
            except Exception as exc:
                print(f"  [ERROR] {domain} failed: {exc}")
                failed = True
                break

        if failed:
            print(f"  [SKIP] Config {config_label} aborted — cleaning up and continuing.")
            cleanup_temp_config(config_label)
            continue

        # Evaluate
        print(f"\n  Running 60-question evaluation...")
        try:
            t0  = time.time()
            row = evaluate_config(config_label, query_embeddings)
            csv_rows.append(row)
            elapsed = time.time() - t0

            prod_tag = "  ← PRODUCTION" if row["is_production"] else ""
            print(f"\n  Results ({elapsed:.1f}s):{prod_tag}")
            print(f"    Diabetes     R@1={row['diabetes_r1']*100:5.1f}%  MRR={row['diabetes_mrr']:.4f}")
            print(f"    Hypertension R@1={row['hypertension_r1']*100:5.1f}%  MRR={row['hypertension_mrr']:.4f}")
            print(f"    Cholesterol  R@1={row['cholesterol_r1']*100:5.1f}%  MRR={row['cholesterol_mrr']:.4f}")
            print(f"    {'─'*44}")
            print(f"    Overall      R@1={row['overall_r1']*100:5.1f}%  "
                  f"MRR={row['overall_mrr']:.4f}  Hit@5={row['overall_hit5']*100:.1f}%")
        except Exception as exc:
            print(f"  [ERROR] Evaluation failed for config {config_label}: {exc}")

        # Save incrementally after every config
        with RESULTS_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
            writer.writeheader()
            writer.writerows(csv_rows)

        # Clean up temp indexes immediately
        cleanup_temp_config(config_label)
        print(f"\n  [OK] Temp index deleted. Results saved to CSV.")

    # Clean up temp root if empty
    if TEMP_INDEX_ROOT.exists() and not any(TEMP_INDEX_ROOT.iterdir()):
        try:
            TEMP_INDEX_ROOT.rmdir()
        except PermissionError:
            pass

    if not csv_rows:
        print("\n[ERROR] No configurations completed. Check errors above.")
        return

    # ── Final CSV save ────────────────────────────────────────────────────────
    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\n  All results saved to: {RESULTS_CSV}")

    # ── Summary table ─────────────────────────────────────────────────────────
    print_summary_table(csv_rows)

    # ── Heatmap ───────────────────────────────────────────────────────────────
    generate_heatmap(csv_rows)

    # ── Decision ──────────────────────────────────────────────────────────────
    better = [
        r for r in csv_rows
        if not r["is_production"]
        and r["overall_mrr"]  > PRODUCTION_MRR
        and r["overall_hit5"] >= PRODUCTION_HIT_RATE
        and r["diabetes_r1"]     >= DOMAIN_R1_FLOOR
        and r["hypertension_r1"] >= DOMAIN_R1_FLOOR
        and r["cholesterol_r1"]  >= DOMAIN_R1_FLOOR
    ]

    total_time = time.time() - experiment_start
    print(f"\n{'='*65}")
    print(f"  EXPERIMENT COMPLETE  ({total_time/60:.1f} min total)")
    print(f"{'='*65}")

    if better:
        best = max(better, key=lambda r: r["overall_mrr"])
        delta = best["overall_mrr"] - PRODUCTION_MRR
        print(f"\n  ★  BETTER CONFIGURATION FOUND:")
        print(f"     Config {best['config']}  "
              f"MRR={best['overall_mrr']:.4f}  "
              f"(production: {PRODUCTION_MRR:.4f},  Δ +{delta:.4f})")
        print(f"     Hit@5={best['overall_hit5']*100:.1f}%  "
              f"(threshold: ≥{PRODUCTION_HIT_RATE*100:.1f}% ✓)")
        print(f"     Diabetes R@1={best['diabetes_r1']*100:.1f}%  "
              f"Hypertension R@1={best['hypertension_r1']*100:.1f}%  "
              f"Cholesterol R@1={best['cholesterol_r1']*100:.1f}%")
        print(f"\n  ⚠  Production indexes have NOT been modified.")
        print(f"\n  Config {best['config']} achieved MRR {best['overall_mrr']:.4f}. "
              f"Shall I rebuild production indexes? (yes/no)")
    else:
        prod_row = next((r for r in csv_rows if r["is_production"]), None)
        if prod_row:
            print(f"\n  Config A (production) MRR={prod_row['overall_mrr']:.4f}")
        best_any = max(csv_rows, key=lambda r: r["overall_mrr"])
        print(f"\n  Current production settings (Config A) confirmed OPTIMAL.")
        print(f"  No alternative config passed all three thresholds:")
        print(f"    MRR > {PRODUCTION_MRR:.4f}  AND  Hit@5 ≥ {PRODUCTION_HIT_RATE*100:.1f}%  "
              f"AND  all domain R@1 ≥ {DOMAIN_R1_FLOOR*100:.0f}%")
        print(f"  Best alternative: Config {best_any['config']}  "
              f"MRR={best_any['overall_mrr']:.4f}")
        print(f"  Production indexes will NOT be modified.")

    print(f"{'='*65}\n")


if __name__ == "__main__":
    os.chdir(ROOT)
    run_experiment()
