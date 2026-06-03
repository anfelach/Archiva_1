# RAG Pipeline Evaluation Report

## 1. Introduction

This report presents the evaluation methodology and results for a multi-agent healthcare Retrieval-Augmented Generation (RAG) chatbot covering three medical domains: diabetes, hypertension, and cholesterol. The system uses a 6-stage pipeline (Gatekeeper, Coordinator, Domain Agent, Citation Validator, Safety Filter, Output Formatter) and retrieves evidence from clinical guidelines indexed in FAISS vector stores.

The evaluation addresses two objectives:
1. **Measure pipeline quality** across retrieval, component, and end-to-end stages using established RAG metrics.
2. **Compare two LLM-as-a-judge frameworks** (RAGAS and DeepEval) to understand how evaluation methodology impacts reported scores.

---

## 2. Evaluation Framework

### 2.1 Architecture

A dedicated `evaluation/` module was built with the following structure:

| File | Purpose |
|------|---------|
| `config.py` | Azure OpenAI credentials, constants, CSV schemas |
| `dataset.py` | 130 evaluation questions across 7 categories |
| `helpers.py` | Re-exports retrieval and scoring utilities |
| `deepeval_judge.py` | DeepEval metric setup and scoring helpers |
| `run_retrieval_eval.py` | Stage 1: retrieval quality evaluation |
| `run_component_eval.py` | Stage 2: domain agent response evaluation |
| `run_pipeline_eval.py` | Stage 3: full end-to-end pipeline evaluation |
| `report.py` | CSV aggregation and markdown report generation |
| `run_all.py` | CLI entry point with `--stage`, `--framework`, `--category` flags |
| `judge_analysis.ipynb` | Statistical analysis notebook comparing RAGAS and DeepEval |

### 2.2 Evaluation Stages

| Stage | What It Evaluates | Input | Metrics |
|-------|-------------------|-------|---------|
| **Stage 1: Retrieval** | FAISS vector search quality | Question + domain | Context Precision, Context Recall |
| **Stage 2: Component** | Domain agent response quality (pre-safety filter) | Question → Gatekeeper → Coordinator → Domain Agent | Faithfulness, Answer Relevancy |
| **Stage 3: Pipeline** | Full end-to-end user-facing output | Question → all 6 pipeline stages | Faithfulness, Answer Relevancy + Routing Accuracy, Citation Presence, Safety Modifications, Latency |

### 2.3 Dataset

130 evaluation questions were compiled from existing test sets and newly created edge cases:

| Category | Count | Purpose |
|----------|-------|---------|
| Retrieval | 78 | Guideline-specific factual questions (Stage 1) |
| Response | 18 | Patient-facing questions with lab values (Stage 2 & 3) |
| Cross-domain | 9 | Questions spanning multiple medical conditions |
| Adversarial | 9 | Prompt injection, impossible values, off-topic queries |
| Edge case | 6 | Exact boundary threshold values (e.g., HbA1c = 5.7%) |
| Symptom-only | 6 | Symptom descriptions without lab values |
| Informational | 4 | Pure guideline questions (non-personal) |

Each question includes: `id`, `domain`, `category`, `question`, `ground_truth`, and `expected_behavior`.

### 2.4 Evaluation Frameworks

Both frameworks use **GPT-4o** (`gpt-4o-omer` via Azure OpenAI) as the judge LLM and were run on the same questions, answers, and retrieved contexts.

**RAGAS (v0.2.15)** — Retrieval Augmented Generation Assessment. Uses LLM-as-a-judge with a support-based evaluation philosophy.

**DeepEval (v4.0.0)** — Uses LLM-as-a-judge with a contradiction-based evaluation philosophy and provides textual reasoning for each score.

### 2.5 Response Cleaning

A preprocessing step was applied to all model responses before scoring to remove formatting noise:
- Citation markers (e.g., `[1, p.13]`)
- Reference blocks (`--- References ---`)
- Safety disclaimers
- Markdown section headers
- Follow-up questions

This ensures RAGAS and DeepEval evaluate only the core medical content, not pipeline formatting artifacts.

---

## 3. Results

### 3.1 Stage 1 — Retrieval Quality (78 questions)

| Domain | RAGAS Precision | RAGAS Recall | DeepEval Precision | DeepEval Recall |
|--------|----------------|-------------|-------------------|----------------|
| Cholesterol | 0.6806 | 0.7301 | 0.7825 | 0.9000 |
| Diabetes | 0.5975 | 0.7314 | 0.5840 | 0.9444 |
| Hypertension | 0.6780 | 0.7336 | 0.7361 | 0.9000 |
| **Overall** | **0.6520** | **0.7317** | **0.7024** | **0.9146** |

**Interpretation:** Retrieval quality is moderate. Context Precision (~0.65–0.70) indicates that roughly 30–35% of retrieved chunks are not directly useful for answering the question. Context Recall is higher, meaning the retrieved set generally covers the information needed. DeepEval scores higher on recall (0.91 vs 0.73) because it uses a broader definition of "coverage."

### 3.2 Stage 2 — Component Response Quality (18 questions)

| Domain | RAGAS Faithfulness | RAGAS Relevancy | DeepEval Faithfulness | DeepEval Relevancy |
|--------|-------------------|----------------|----------------------|-------------------|
| Cholesterol | 0.5143 | 0.6591 | 0.7000 | 1.0000 |
| Diabetes | 0.9444 | 0.6356 | 1.0000 | 0.9583 |
| Hypertension | 0.5433 | 0.6946 | 0.9000 | 0.9192 |
| **Overall** | **0.6847** | **0.6614** | **0.8750** | **0.9591** |

**Interpretation:** Domain agents produce reasonably faithful responses (RAGAS 0.68). Diabetes performs best (0.94), while cholesterol and hypertension are weaker. The gap between RAGAS and DeepEval faithfulness (+0.19) is smaller here than in Stage 3, suggesting domain agents are better grounded before the pipeline adds formatting.

### 3.3 Stage 3 — Full Pipeline Quality (52 questions)

| Domain | RAGAS Faithfulness | RAGAS Relevancy | DeepEval Faithfulness | DeepEval Relevancy |
|--------|-------------------|----------------|----------------------|-------------------|
| Cholesterol | 0.4284 | 0.4878 | 0.9798 | 0.7651 |
| Diabetes | 0.4957 | 0.6734 | 0.9951 | 0.8625 |
| Hypertension | 0.3329 | 0.6093 | 0.9284 | 0.9092 |
| **Overall** | **0.4240** | **0.5911** | **0.9694** | **0.8425** |

**Pipeline-Specific Metrics:**
- Routing Accuracy: 82.7% (43/52 questions routed to the correct domain agent)
- Citation Presence: 78.8% (41/52 responses include source citations)
- Safety Modifications: 44.2% (23/52 responses modified by safety filter)
- Escalations Triggered: 2/52
- Mean Latency: 68.0s (median 56.6s, range 1.8s–270.1s)

**By Question Category (RAGAS):**

| Category | Faithfulness | Relevancy | Count |
|----------|-------------|-----------|-------|
| Cross-domain | 0.5687 | 0.6446 | 9 |
| Response | 0.4155 | 0.7082 | 18 |
| Informational | 0.4071 | 0.8356 | 4 |
| Adversarial | 0.3950 | 0.4965 | 9 |
| Symptom-only | 0.3882 | 0.2393 | 6 |
| Edge case | 0.3132 | 0.4582 | 6 |

### 3.4 Pipeline vs Component Comparison

| Metric | Component (Stage 2) | Pipeline (Stage 3) | Delta |
|--------|--------------------|--------------------|-------|
| Faithfulness (RAGAS) | 0.6847 | 0.4240 | **-0.2607** |
| Answer Relevancy (RAGAS) | 0.6614 | 0.5911 | -0.0703 |

The full pipeline scores lower than the raw component output. The -0.26 faithfulness drop indicates that the Citation Validator, Safety Filter, and Output Formatter stages introduce content that is not strictly grounded in the retrieved context (e.g., safety disclaimers, structured formatting, follow-up questions that were not fully removed by the response cleaner).

---

## 4. Framework Comparison: RAGAS vs DeepEval

### 4.1 Overall Score Comparison

| Metric | RAGAS | DeepEval | Delta |
|--------|-------|----------|-------|
| Faithfulness | 0.4877 | 0.9462 | **+0.4585** |
| Answer Relevancy | 0.5909 | 0.8741 | +0.2833 |
| Context Precision | 0.6533 | 0.7024 | +0.0491 |
| Context Recall | 0.7350 | 0.9146 | +0.1796 |

DeepEval consistently scores higher across all metrics. The largest gap is in faithfulness (+0.46).

### 4.2 Statistical Agreement

| Metric | n | Pearson r | Spearman ρ | Cohen's κ |
|--------|---|-----------|------------|-----------|
| Faithfulness | 65 | 0.1959 | 0.0752 | 0.0323 |
| Answer Relevancy | 59 | 0.2479 | 0.1708 | 0.0299 |
| Context Precision | 77 | **0.7384** | **0.6992** | **0.6196** |
| Context Recall | 73 | 0.5043 | 0.4889 | 0.1842 |

**Interpretation:**
- **Context Precision** shows strong agreement (Pearson r = 0.74, κ = 0.62) — both frameworks largely agree on which retrieval chunks are relevant.
- **Faithfulness** shows near-zero agreement (Pearson r = 0.20, κ = 0.03) — the frameworks fundamentally disagree on what constitutes a "faithful" response.
- **Answer Relevancy** also shows poor agreement (κ = 0.03) due to methodological differences.

### 4.3 Root Cause Analysis

The disagreement stems from how each framework defines faithfulness:

| Aspect | RAGAS | DeepEval |
|--------|-------|----------|
| **Core question to the judge** | "Can this claim be **directly inferred** from the context?" | "Does this claim **contradict** the context?" |
| **Verdict scale** | Binary: 1 (can infer) or 0 (cannot infer) | Ternary: yes (agrees), no (contradicts), idk (ambiguous) |
| **Treatment of unverifiable claims** | Scored as 0 (unfaithful) | Scored as "idk" (neutral — no penalty) |
| **Practical effect** | A response citing "AHA guidelines" when the context contains "ESH guidelines" is penalized, even if the medical facts are identical | The same response is not penalized because the facts don't contradict |

**Example:** For the question "Is 130/80 mmHg Stage 1 hypertension?", the model answered correctly using "AHA guidelines" but the retrieved context was from "ESH 2023." RAGAS scored faithfulness at 0.06 (nearly all claims unsupported). DeepEval scored 0.50 (one actual contradiction about classification).

### 4.4 What Each Framework Measures

- **RAGAS** measures **traceability**: Can every claim in the response be traced back to a specific source document? This is critical for regulatory and audit contexts.
- **DeepEval** measures **safety**: Does the response say anything that contradicts the medical evidence? This is critical for patient-facing applications.

For a healthcare RAG system, both perspectives are valuable. A low RAGAS score with a high DeepEval score means: "The response is medically safe but uses knowledge beyond the retrieved documents."

---

## 5. Key Findings

1. **Retrieval quality is the bottleneck.** Context Precision of 0.65 means 35% of retrieved chunks are noise. Improving retrieval (better embeddings, reranking, hybrid search) would improve downstream scores.

2. **The pipeline degrades faithfulness.** The full pipeline scores 0.26 lower on faithfulness than the raw domain agent output. Post-processing stages (safety filter, citation validator, output formatter) introduce ungrounded content.

3. **Edge cases and symptom-only questions are hardest.** These categories have the lowest faithfulness (0.31, 0.39) and relevancy (0.46, 0.24). The pipeline struggles with boundary values and reasoning without lab data.

4. **Routing accuracy is strong at 83%**, but 17% misrouting means some questions reach the wrong domain agent.

5. **Framework choice dramatically impacts reported scores.** The same pipeline gets faithfulness of 0.49 (RAGAS) or 0.95 (DeepEval). Research papers must specify which framework was used and explain the evaluation philosophy.

6. **DeepEval's textual reasoning is uniquely valuable for debugging.** It identifies specific misclassifications (e.g., "LDL 148 mg/dL incorrectly classified as borderline high") that RAGAS doesn't surface.

---

## 6. Future Work

### 6.1 Retrieval Improvements
- **Hybrid search**: Combine FAISS vector similarity with BM25 keyword matching to reduce irrelevant chunk retrieval.
- **Cross-encoder reranking**: Apply a cross-encoder model to rerank the top-k retrieved chunks before passing to the domain agent.
- **Evaluation of all 7 retrieval strategies**: The current evaluation uses the baseline strategy only. Running all strategies (llm_filter, threshold, hybrid, cross_encoder, hyde, soft_llm_filter) would identify the optimal approach.
- **k-value sweep**: Systematically test k = 3, 4, 5, 6, 8, 10 to find the optimal number of retrieved chunks.

### 6.2 Pipeline Improvements
- **Ground truth alignment**: Update ground truth answers to reference the actual indexed guidelines (ESH/ESC European guidelines) rather than AHA/ADA American guidelines. This would improve RAGAS scores without changing the pipeline.
- **Cholesterol retrieval**: The cholesterol domain shows the weakest scores. The FAISS index may lack coverage for certain treatment thresholds (e.g., LDL = 190 mg/dL statin recommendations).
- **Schema fix**: The cholesterol agent's Pydantic schema lacks a "low_hdl" category, causing HDL-related queries to fail with a validation error.
- **Safety filter tuning**: 44% of responses are modified by the safety filter. Investigate whether these modifications help or hurt faithfulness scores.

### 6.3 Evaluation Extensions
- **Run the remaining 27 pipeline questions** (response + cross-domain categories) to complete the full 43-question Stage 3 evaluation.
- **Human evaluation**: Compare a sample of LLM-judged scores against human expert ratings to establish which framework better correlates with human judgment.
- **Inter-run consistency**: Run the same evaluation multiple times to measure score variance (LLM judges can produce different scores on the same input).
- **Additional DeepEval metrics**: Toxicity, Bias, and G-Eval (custom criteria) could provide additional quality dimensions.
- **Claim-level analysis**: For the same answer, extract the claims identified by each framework and compare at the individual claim level — do they decompose answers differently?

### 6.4 Research Directions
- **Calibration study**: Are either framework's scores well-calibrated? Does a faithfulness score of 0.8 actually mean 80% of claims are supported?
- **Prompt sensitivity**: How much do judge scores change if we modify the judge prompt slightly? This would measure the robustness of each framework.
- **Domain-specific judge tuning**: Fine-tune evaluation prompts for medical content, where paraphrasing between equivalent guidelines (AHA vs ESH) should not be penalized.

---

## 7. Appendix: Technical Details

### 7.1 Infrastructure
- **Judge LLM**: GPT-4o (`gpt-4o-omer`) via Azure OpenAI
- **Embedding model**: text-embedding-3-large (3072 dimensions) via Azure OpenAI
- **Vector store**: FAISS (CPU-based)
- **Frameworks**: RAGAS v0.2.15, DeepEval v4.0.0
- **Rate limiting**: 15-second sleep between questions to avoid Azure API throttling

### 7.2 Reproducibility
All evaluation code is in the `evaluation/` directory. To reproduce:

```bash
# Stage 1 — Retrieval (78 questions, ~60 min)
python -m evaluation.run_all --stage retrieval --framework both

# Stage 2 — Component (18 questions, ~30 min)
python -m evaluation.run_all --stage component --framework both

# Stage 3 — Pipeline (43 questions, ~90 min)
python -m evaluation.run_all --stage pipeline --framework both

# Generate report
python -m evaluation.run_all --report-only
```

### 7.3 Output Files
| File | Contents |
|------|----------|
| `results/retrieval_baseline_k6.csv` | Stage 1 scores (78 rows, RAGAS + DeepEval) |
| `results/component_baseline.csv` | Stage 2 scores (18 rows, RAGAS + DeepEval) |
| `results/pipeline_baseline.csv` | Stage 3 scores (52 rows, RAGAS + DeepEval + pipeline metrics) |
| `results/evaluation_report.md` | Auto-generated summary report |
| `judge_analysis.ipynb` | Statistical analysis notebook with plots |
| `results/scatter_ragas_vs_deepeval.png` | Scatter plots comparing framework scores |
| `results/bland_altman_ragas_vs_deepeval.png` | Bland-Altman bias analysis plots |
| `results/quadrant_agreement.png` | Pass/fail agreement visualization |
| `results/faithfulness_by_category.png` | Per-category framework comparison |
| `results/delta_distributions.png` | Distribution of score differences |
