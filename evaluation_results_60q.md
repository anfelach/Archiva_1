# RAG Retrieval Evaluation Results — 60-Question Benchmark
**Project:** SynergisticAI — Multi-Agent Healthcare RAG System
**Domains:** Diabetes, Hypertension, Cholesterol (20 questions each)
**Embedding Model:** Azure OpenAI text-embedding-3-large (3072-dim)
**Ground Truth:** Corrected annotation (13 questions updated with additional valid source IDs)

---

## Production Index Configuration

| Document Type | Chunk Size | Overlap | Examples |
|---|---|---|---|
| guideline | 800 | 80 | ADA, ESH, NICE, AHA, ESC, WHO HTN |
| review | 1500 | 150 | MDPI series, AHA HTN pathophysiology |
| overview | 800 | 80 | WHO DIA, CDC DIA |
| pathway | 800 | 80 | ACC CHOL 001-002 |
| consensus | 1200 | 120 | WHF CHOL |

> Selected via 7-configuration ablation study (Configs A–G). Config B achieved Overall MRR 0.9089 vs production baseline 0.8917.

---

## Final Comparison Table (Post-Rebuild)

| Configuration | Diabetes R@1 | Hypertension R@1 | Cholesterol R@1 | Overall Hit Rate@5 | Overall MRR |
|---|---|---|---|---|---|
| **Pure FAISS (new indexes)** | **95.0%** | **85.0%** | **85.0%** | **93.3%** | **0.9006** |
| Pure FAISS (old indexes) | 95.0% | 80.0% | 80.0% | 93.3% | 0.8917 |
| BAAI re-ranking (new indexes) | 85.0% | 80.0% | 65.0% | 93.3% | 0.8339 |
| BM25 hybrid RRF (new indexes) | 90.0% | 50.0% | 70.0% | 90.0% | 0.7744 |
| BAAI re-ranking (old indexes) | 85.0% | 85.0% | 60.0% | 93.3% | 0.836 |
| BM25 hybrid RRF (old indexes) | 85.0% | 60.0% | 65.0% | 93.3% | 0.780 |
| MiniLM (not re-run) | 65.0% | 60.0% | 45.0% | — | — |

---

## Experiment 1 — Pure FAISS Baseline (New Indexes — Config B)
> Re-run after rebuilding production indexes with document-type-aware Config B chunking.
> Date: 2026-03-28

| Domain | N | R@1 | R@3 | Hit Rate@5 | MRR |
|---|---|---|---|---|---|
| Diabetes | 20 | 95.0% | 95.0% | 95.0% | 0.9500 |
| Hypertension | 20 | 85.0% | 90.0% | 90.0% | 0.8600 |
| Cholesterol | 20 | 85.0% | 90.0% | 95.0% | 0.8917 |
| **Overall** | **60** | **88.3%** | **91.7%** | **93.3%** | **0.9006** |

**vs old indexes:** Hypertension R@1 +5pp, Cholesterol R@1 +5pp, Overall MRR +0.0089

---

## Experiment 2 — Pure FAISS Baseline (Old Indexes — reference)
> Run on corrected ground truth with original production chunking (guideline 1000/150, review 1500/250).

| Domain | N | R@1 | R@3 | Hit Rate@5 | MRR |
|---|---|---|---|---|---|
| Diabetes | 20 | 95.0% | 95.0% | 95.0% | 0.9500 |
| Hypertension | 20 | 80.0% | 85.0% | 90.0% | 0.8375 |
| Cholesterol | 20 | 80.0% | 90.0% | 95.0% | 0.8875 |
| **Overall** | **60** | **85.0%** | **90.0%** | **93.3%** | **0.8917** |

---

## Experiment 3 — BAAI/bge-reranker-large (New Indexes)
> FAISS retrieves Top-10, BAAI cross-encoder re-ranks, evaluated on Top-5.
> Date: 2026-03-28

| Domain | N | R@1 | R@3 | Hit Rate@5 | MRR |
|---|---|---|---|---|---|
| Diabetes | 20 | 85.0% | 95.0% | 95.0% | 0.9000 |
| Hypertension | 20 | 80.0% | 85.0% | 90.0% | 0.8350 |
| Cholesterol | 20 | 65.0% | 95.0% | 95.0% | 0.7667 |
| **Overall** | **60** | **76.7%** | **91.7%** | **93.3%** | **0.8339** |

**Key observation:** Re-ranking continues to hurt R@1 vs pure FAISS. Hit@5 holds at 93.3% — correct sources are in the top 5 but not always ranked #1 after re-ranking.

---

## Experiment 4 — BM25 + FAISS Hybrid RRF (New Indexes)
> FAISS (Top-60) and BM25 (Top-60) combined via Reciprocal Rank Fusion (k=60), evaluated on Top-5.
> Date: 2026-03-28

| Domain | N | R@1 | R@3 | Hit Rate@5 | MRR |
|---|---|---|---|---|---|
| Diabetes | 20 | 90.0% | 95.0% | 95.0% | 0.9250 |
| Hypertension | 20 | 50.0% | 75.0% | 85.0% | 0.6283 |
| Cholesterol | 20 | 70.0% | 80.0% | 90.0% | 0.7700 |
| **Overall** | **60** | **70.0%** | **83.3%** | **90.0%** | **0.7744** |

**Key observation:** BM25 fusion significantly hurts Hypertension (−35pp R@1 vs pure FAISS). Smaller chunks from Config B produce more granular BM25 tokens, increasing keyword noise in the fusion step. Pure FAISS remains superior.

---

## Experiment 5 — MiniLM Re-ranking (Not Re-run)
> Results from original run. Retained for reference only.

| Domain | R@1 |
|---|---|
| Diabetes | 65.0% |
| Hypertension | 60.0% |
| Cholesterol | 45.0% |

---

## Chunk Size Ablation Summary (7 Configs, Doc-Type-Aware)

| Config | Guideline | Review | Overview | Pathway | Consensus | Overall MRR | Hit@5 |
|---|---|---|---|---|---|---|---|
| **B ★** | 800/80 | 1500/150 | 800/80 | 900/90 | 1200/120 | **0.9089** | 93.3% |
| E | 800/80 | 1500/150 | 1000/100 | 1000/100 | 1500/150 | 0.9089 | 93.3% |
| C | 800/80 | 1200/120 | 700/70 | 800/80 | 1200/120 | 0.9006 | 93.3% |
| G | 800/80 | 1000/100 | 800/80 | 900/90 | 1000/100 | 0.9006 | 93.3% |
| F | 800/80 | 800/80 | 800/80 | 800/80 | 800/80 | 0.8922 | 93.3% |
| **A (old prod)** | 1000/150 | 1500/250 | 1200/200 | 1200/200 | 1200/200 | 0.8917 | 93.3% |
| D | 900/90 | 1500/150 | 800/80 | 900/90 | 1300/130 | 0.8903 | 93.3% |

> Config B selected: simplest settings, tied-best MRR, no domain R@1 below 75%.

---

## Summary and Recommendation

**Pure FAISS with Config B indexes is the best retrieval configuration.** Smaller guideline chunks (800 vs 1000 chars) improve R@1 for both Hypertension (+5pp) and Cholesterol (+5pp) while maintaining Diabetes at 95%.

| Rank | Method | Overall R@1 | Hit@5 | MRR |
|---|---|---|---|---|
| 1 | **Pure FAISS (Config B)** | **88.3%** | **93.3%** | **0.9006** |
| 2 | BAAI re-ranking (Config B) | 76.7% | 93.3% | 0.8339 |
| 3 | BM25 hybrid RRF (Config B) | 70.0% | 90.0% | 0.7744 |
| 4 | MiniLM re-ranking | ~57% | — | — |
