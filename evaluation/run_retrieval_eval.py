"""
Stage 1: Retrieval Quality — Context Precision + Context Recall.
Evaluates whether FAISS retrieval finds the right document chunks.
"""
import csv
import time

from evaluation.config import RESULTS_DIR, RATE_LIMIT_SLEEP, K_DEFAULT, CSV_FIELDNAMES
from evaluation.helpers import retrieve_contexts, build_ragas_judge, _extract_score, ragas_evaluate, Dataset
from evaluation.dataset import RETRIEVAL_QUESTIONS


def _save_csv(records, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(records)


def _empty_de_fields():
    return {
        "de_faithfulness": "", "de_answer_relevancy": "",
        "de_ctx_precision": "", "de_ctx_recall": "",
        "de_hallucination": "",
        "de_faithfulness_reason": "", "de_answer_relevancy_reason": "",
        "de_ctx_precision_reason": "", "de_ctx_recall_reason": "",
        "de_hallucination_reason": "",
    }


def run_stage1(strategy="baseline", k=K_DEFAULT, questions=None, framework="ragas"):
    questions = questions or RETRIEVAL_QUESTIONS

    ragas_metrics = None
    de_judge = None
    de_runner = None

    if framework in ("ragas", "both"):
        _, _, ctx_precision, ctx_recall, _, _ = build_ragas_judge()
        ragas_metrics = (ctx_precision, ctx_recall)

    if framework in ("deepeval", "both"):
        from evaluation.helpers import get_deepeval_judge, get_deepeval_test_case, get_deepeval_runner
        de_judge = get_deepeval_judge()
        de_runner = get_deepeval_runner()

    print("\n" + "=" * 60)
    print("  STAGE 1 — RETRIEVAL QUALITY")
    print(f"  Metrics: Context Precision + Context Recall")
    print(f"  Questions: {len(questions)}  |  k={k}  |  strategy={strategy}  |  framework={framework}")
    print("=" * 60 + "\n")

    records = []
    partial_path = RESULTS_DIR / f"retrieval_{strategy}_k{k}.csv"

    for i, q in enumerate(questions, start=1):
        qid = q["id"]
        domain = q["domain"]
        question = q["question"]
        ground_truth = q["ground_truth"]
        category = q.get("category", "retrieval")

        print(f"  [{i}/{len(questions)}] {domain} | {question[:70]}...")

        try:
            contexts = retrieve_contexts(question, domain, k=k, strategy=strategy)
            if not contexts:
                raise ValueError("No contexts retrieved")

            record = {
                "stage": 1, "domain": domain, "category": category,
                "question_id": qid, "question": question,
                "context_precision": "", "context_recall": "",
                "faithfulness": "", "answer_relevancy": "",
                **_empty_de_fields(),
            }

            # RAGAS scoring
            if ragas_metrics:
                ds = Dataset.from_dict({
                    "question": [question],
                    "contexts": [contexts],
                    "ground_truth": [ground_truth],
                    "answer": ["N/A"],
                })
                result = ragas_evaluate(ds, metrics=list(ragas_metrics))
                cp = _extract_score(result, ragas_metrics[0].name)
                cr = _extract_score(result, ragas_metrics[1].name)
                record["context_precision"] = cp
                record["context_recall"] = cr
                print(f"    RAGAS  — Precision={cp:.4f}  Recall={cr:.4f}")

            # DeepEval scoring
            if de_judge:
                from evaluation.helpers import get_deepeval_test_case
                tc = get_deepeval_test_case(question, "N/A", ground_truth, contexts)
                de_metrics = [de_judge["ctx_precision"], de_judge["ctx_recall"]]
                scores, reasons = de_runner(tc, de_metrics)
                record["de_ctx_precision"] = scores.get("ContextualPrecisionMetric")
                record["de_ctx_recall"] = scores.get("ContextualRecallMetric")
                record["de_ctx_precision_reason"] = reasons.get("ContextualPrecisionMetric", "")
                record["de_ctx_recall_reason"] = reasons.get("ContextualRecallMetric", "")
                print(f"    DeepEval — Precision={record['de_ctx_precision']}  Recall={record['de_ctx_recall']}")

            records.append(record)

        except Exception as e:
            print(f"    ERROR: {e}")
            records.append({
                "stage": 1, "domain": domain, "category": category,
                "question_id": qid, "question": question,
                "context_precision": None, "context_recall": None,
                "faithfulness": "", "answer_relevancy": "",
                **_empty_de_fields(),
            })

        if i % 5 == 0:
            _save_csv(records, partial_path)
            print(f"    [Checkpoint: {i} questions saved]\n")

        if i < len(questions):
            time.sleep(RATE_LIMIT_SLEEP)

    _save_csv(records, partial_path)
    print(f"\n  Results saved to {partial_path}")
    return records
