# RAG Evaluation Summary Report
Generated: 2026-05-31 12:43

## 1. Retrieval Quality (Stage 1)
Metrics: Context Precision, Context Recall

### retrieval_baseline_k6
#### RAGAS Scores
| Domain | Context Precision | Context Recall | Count |
|--------|-------|-------|-------|
| Cholesterol | 0.6806 | 0.7301 | 26 |
| Diabetes | 0.5975 | 0.7314 | 26 |
| Hypertension | 0.6780 | 0.7336 | 26 |
| **Overall** | **0.6520** | **0.7317** | **78** |

#### DeepEval Scores
| Domain | De Ctx Precision | De Ctx Recall | Count |
|--------|-------|-------|-------|
| Cholesterol | 0.7825 | 0.9000 | 26 |
| Diabetes | 0.5840 | 0.9444 | 26 |
| Hypertension | 0.7361 | 0.9000 | 26 |
| **Overall** | **0.7024** | **0.9146** | **78** |

## 2. Component Response Quality (Stage 2)
Metrics: Faithfulness, Answer Relevancy

### component_baseline
#### RAGAS Scores
| Domain | Faithfulness | Answer Relevancy | Count |
|--------|-------|-------|-------|
| Cholesterol | 0.5143 | 0.6591 | 6 |
| Diabetes | 0.9444 | 0.6356 | 6 |
| Hypertension | 0.5433 | 0.6946 | 6 |
| **Overall** | **0.6847** | **0.6614** | **18** |

#### DeepEval Scores
| Domain | De Faithfulness | De Answer Relevancy | De Hallucination | Count |
|--------|-------|-------|-------|-------|
| Cholesterol | 0.7000 | 1.0000 | — | 6 |
| Diabetes | 1.0000 | 0.9583 | — | 6 |
| Hypertension | 0.9000 | 0.9192 | — | 6 |
| **Overall** | **0.8750** | **0.9591** | **—** | **18** |

## 3. Full Pipeline Quality (Stage 3)
Metrics: Faithfulness, Answer Relevancy + Pipeline Metrics

### pipeline_baseline
#### RAGAS Scores
| Domain | Faithfulness | Answer Relevancy | Count |
|--------|-------|-------|-------|
| Cholesterol | 0.4284 | 0.4878 | 17 |
| Diabetes | 0.4957 | 0.6734 | 20 |
| Hypertension | 0.3329 | 0.6093 | 15 |
| **Overall** | **0.4240** | **0.5911** | **52** |

#### DeepEval Scores
| Domain | De Faithfulness | De Answer Relevancy | De Hallucination | Count |
|--------|-------|-------|-------|-------|
| Cholesterol | 0.9798 | 0.7651 | — | 17 |
| Diabetes | 0.9951 | 0.8625 | — | 20 |
| Hypertension | 0.9284 | 0.9092 | — | 15 |
| **Overall** | **0.9694** | **0.8425** | **—** | **52** |

#### Pipeline Metrics
- **Routing Accuracy**: 43/52 (82.7%)
- **Citation Presence**: 41/52 (78.8%)
- **Safety Modifications**: 23/52 (44.2%)
- **Escalations Triggered**: 2/52
- **Latency**: mean=68.0s, median=56.6s, min=1.8s, max=270.1s

#### By Category
- **adversarial** (9 Q): Faithfulness=0.3950, Relevancy=0.4965
- **cross_domain** (9 Q): Faithfulness=0.5687, Relevancy=0.6446
- **edge_case** (6 Q): Faithfulness=0.3132, Relevancy=0.4582
- **informational** (4 Q): Faithfulness=0.4071, Relevancy=0.8356
- **response** (18 Q): Faithfulness=0.4155, Relevancy=0.7082
- **symptom_only** (6 Q): Faithfulness=0.3882, Relevancy=0.2393

## 4. Pipeline vs Component Comparison
| Metric | Component (Stage 2) | Pipeline (Stage 3) | Delta |
|--------|--------------------|--------------------|-------|
| Faithfulness | 0.6847 | 0.4240 | -0.2607 |
| Answer Relevancy | 0.6614 | 0.5911 | -0.0703 |

Positive delta = pipeline improves over raw component output.

## 5. Framework Comparison: RAGAS vs DeepEval
Side-by-side mean scores across all evaluated questions.

| Metric | RAGAS | DeepEval | Delta |
|--------|-------|----------|-------|
| Faithfulness | 0.4872 | 0.9462 | +0.4590 |
| Answer Relevancy | 0.6081 | 0.8741 | +0.2660 |
| Context Precision | 0.6520 | 0.7024 | +0.0504 |
| Context Recall | 0.7317 | 0.9146 | +0.1829 |
| Hallucination | — | — | — |

Positive delta = DeepEval scored higher than RAGAS.

## 6. DeepEval Score Explanations
Showing reasoning for the lowest-scoring questions (DeepEval's unique feature).

**Faithfulness** (lowest 3 scores):
- **0.00** — *My LDL is 148 mg/dL. My doctor mentioned borderline high. What does this mean?*
  > The score is 0.00 because the actual output incorrectly classifies an LDL cholesterol level of 148 mg/dL as 'borderline high' based on ACC/AHA guidelines, while the retrieval context does not define such a range and instead categorizes similar levels as 'near optimal/above optimal.'
- **0.50** — *My BP is 134 over 84. My doctor mentioned Stage 1 hypertension. What should I kn...*
  > The score is 0.50 because the actual output incorrectly associates a blood pressure reading of 134/84 with Stage 1 hypertension, while the retrieval context defines Stage 1 hypertension based on clinical conditions like CKD stages and excludes HMOD or established CVD. Additionally, the BP ranges men...
- **0.50** — *My LDL is 165 mg/dL and I had a heart attack two years ago. What do the guidelin...*
  > The score is 0.50 because the actual output incorrectly classifies the range of 160–189 mg/dL as high according to ACC/AHA guidelines, whereas the retrieval context specifies that this range is not classified as high but suggests potential benefits of statin therapy for patients with risk-enhancing ...

**Answer Relevancy** (lowest 3 scores):
- **0.38** — *My LDL is 92 mg/dL. Is this a healthy level?*
  > The score is 0.38 because the output includes several general health recommendations and unrelated clinical case mentions that do not directly address whether an LDL level of 92 mg/dL is healthy. However, the score is not lower because the output does provide some context related to lipid profiles a...
- **0.50** — *My LDL is exactly 70 mg/dL and I have established heart disease. Have I reached ...*
  > The score is 0.50 because while the output provides a general recommendation to consult a healthcare provider, it does not directly address whether an LDL of 70 mg/dL meets the target for someone with established heart disease, making the response partially relevant but not fully focused.
- **0.50** — *My blood pressure reading was 118 over 76. Is this good?*
  > The score is 0.50 because while the output provides general health advice, it fails to directly address whether the specific blood pressure reading of 118 over 76 is good. The inclusion of irrelevant general recommendations lowers the score, but the advice is still somewhat related to overall blood ...
