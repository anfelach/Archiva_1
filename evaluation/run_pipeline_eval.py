"""
Stage 3: Full End-to-End Pipeline RAGAS Evaluation (NEW).
Runs the complete 6-stage pipeline: Gatekeeper -> Coordinator -> Domain Agent ->
Citation Validator -> SafeT -> Output. Evaluates the ACTUAL user-facing response.
"""
import asyncio
import csv
import json
import re
import sys
import time

from agents import Runner

from evaluation.config import RESULTS_DIR, RATE_LIMIT_SLEEP, K_DEFAULT, PIPELINE_CSV_FIELDNAMES
from evaluation.helpers import (
    retrieve_contexts, build_ragas_judge, _extract_score,
    ragas_evaluate, Dataset, bootstrap_agents_sdk, parse_output, orchestrator_agent,
    clean_response_for_eval,
)
from evaluation.dataset import PIPELINE_QUESTIONS


def _save_csv(records, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PIPELINE_CSV_FIELDNAMES)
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


def _extract_pipeline_metrics(parsed, developer_log, expected_domain):
    routing_correct = ""
    has_citations = False
    safety_modified = False
    escalation_triggered = False

    if developer_log:
        route_match = re.search(r"route_to=(\w+)", developer_log)
        if route_match:
            detected = route_match.group(1)
            routing_correct = (detected == expected_domain)

    user_response = ""
    if parsed and isinstance(parsed, dict):
        user_response = parsed.get("user_response", "")
        safet = parsed.get("safet_metadata") or {}
        if isinstance(safet, dict):
            escalation_triggered = bool(safet.get("escalation_required", False))
            mods = safet.get("modifications", [])
            safety_modified = bool(mods)

    has_citations = bool(re.search(r"\[\d+\]", user_response))

    return routing_correct, has_citations, safety_modified, escalation_triggered


async def _run_pipeline_async(strategy="baseline", k=K_DEFAULT, questions=None, framework="ragas"):
    questions = questions or PIPELINE_QUESTIONS

    ragas_metrics = None
    de_judge = None
    de_runner = None

    if framework in ("ragas", "both"):
        _, _, _, _, faithfulness, ans_relevancy = build_ragas_judge()
        ragas_metrics = (faithfulness, ans_relevancy)

    if framework in ("deepeval", "both"):
        from evaluation.helpers import get_deepeval_judge, get_deepeval_test_case, get_deepeval_runner
        de_judge = get_deepeval_judge()
        de_runner = get_deepeval_runner()

    bootstrap_agents_sdk()

    print("\n" + "=" * 60)
    print("  STAGE 3 — FULL PIPELINE EVALUATION")
    print(f"  Metrics: Faithfulness + Answer Relevancy + Pipeline Metrics")
    print(f"  Questions: {len(questions)}  |  framework={framework}")
    print("=" * 60 + "\n")

    records = []
    partial_path = RESULTS_DIR / f"pipeline_{strategy}.csv"

    for i, q in enumerate(questions, start=1):
        qid = q["id"]
        domain = q["domain"]
        question = q["question"]
        ground_truth = q["ground_truth"]
        category = q.get("category", "")

        print(f"  [{i}/{len(questions)}] {domain} | {question[:70]}...")

        t0 = time.time()
        try:
            result = await Runner.run(orchestrator_agent, input=question)
            latency = round(time.time() - t0, 1)

            output = result.final_output
            parsed = None
            if isinstance(output, dict):
                parsed = output
            elif isinstance(output, str):
                parsed = parse_output(output)

            answer = ""
            contexts = []
            developer_log = ""

            if parsed and isinstance(parsed, dict):
                answer = (parsed.get("user_response") or "").strip().replace("\\n", "\n")
                developer_log = parsed.get("developer_log", "")
                evidence = parsed.get("evidence", [])
                for e in evidence:
                    if isinstance(e, dict):
                        txt = e.get("text", "")
                    elif hasattr(e, "text"):
                        txt = e.text
                    else:
                        txt = ""
                    if txt:
                        contexts.append(txt)

            if not answer:
                answer = str(output)[:2000] if output else "No response generated."

            answer = clean_response_for_eval(answer)

            if not contexts:
                contexts = retrieve_contexts(question, domain, k=k, strategy=strategy)

            routing_correct, has_citations, safety_modified, escalation_triggered = \
                _extract_pipeline_metrics(parsed, developer_log, domain)

            # REDIRECT — skip scoring
            if parsed and "REDIRECT" in developer_log:
                print(f"    REDIRECT (latency={latency}s)")
                records.append({
                    "stage": 3, "domain": domain, "category": category,
                    "question_id": qid, "question": question,
                    "context_precision": "", "context_recall": "",
                    "faithfulness": "N/A", "answer_relevancy": "N/A",
                    **_empty_de_fields(),
                    "routing_correct": routing_correct,
                    "has_citations": has_citations,
                    "safety_modified": safety_modified,
                    "escalation_triggered": escalation_triggered,
                    "latency_seconds": latency,
                })
                continue

            record = {
                "stage": 3, "domain": domain, "category": category,
                "question_id": qid, "question": question,
                "context_precision": "", "context_recall": "",
                "faithfulness": "", "answer_relevancy": "",
                **_empty_de_fields(),
                "routing_correct": routing_correct,
                "has_citations": has_citations,
                "safety_modified": safety_modified,
                "escalation_triggered": escalation_triggered,
                "latency_seconds": latency,
            }

            # RAGAS scoring
            if ragas_metrics:
                ds = Dataset.from_dict({
                    "question": [question],
                    "answer": [answer],
                    "contexts": [contexts],
                    "ground_truth": [ground_truth],
                })
                ragas_result = ragas_evaluate(ds, metrics=list(ragas_metrics))
                fa = _extract_score(ragas_result, ragas_metrics[0].name)
                ar = _extract_score(ragas_result, ragas_metrics[1].name)
                record["faithfulness"] = fa
                record["answer_relevancy"] = ar
                print(f"    RAGAS  — Faithfulness={fa:.4f}  Relevancy={ar:.4f}")

            # DeepEval scoring
            if de_judge:
                from evaluation.helpers import get_deepeval_test_case
                tc = get_deepeval_test_case(question, answer, ground_truth, contexts)
                de_metrics = [de_judge["faithfulness"], de_judge["answer_relevancy"], de_judge["hallucination"]]
                scores, reasons = de_runner(tc, de_metrics)
                record["de_faithfulness"] = scores.get("FaithfulnessMetric")
                record["de_answer_relevancy"] = scores.get("AnswerRelevancyMetric")
                record["de_hallucination"] = scores.get("HallucinationMetric")
                record["de_faithfulness_reason"] = reasons.get("FaithfulnessMetric", "")
                record["de_answer_relevancy_reason"] = reasons.get("AnswerRelevancyMetric", "")
                record["de_hallucination_reason"] = reasons.get("HallucinationMetric", "")
                print(f"    DeepEval — Faithfulness={record['de_faithfulness']}  "
                      f"Relevancy={record['de_answer_relevancy']}  "
                      f"Hallucination={record['de_hallucination']}")

            print(f"    Citations={has_citations}  SafetyMod={safety_modified}  Latency={latency}s")
            records.append(record)

        except Exception as e:
            latency = round(time.time() - t0, 1)
            print(f"    ERROR ({latency}s): {e}")
            records.append({
                "stage": 3, "domain": domain, "category": category,
                "question_id": qid, "question": question,
                "context_precision": "", "context_recall": "",
                "faithfulness": None, "answer_relevancy": None,
                **_empty_de_fields(),
                "routing_correct": "", "has_citations": False,
                "safety_modified": False, "escalation_triggered": False,
                "latency_seconds": latency,
            })

        if i % 5 == 0:
            _save_csv(records, partial_path)
            print(f"    [Checkpoint: {i} questions saved]\n")

        if i < len(questions):
            time.sleep(RATE_LIMIT_SLEEP)

    _save_csv(records, partial_path)
    print(f"\n  Results saved to {partial_path}")
    return records


def run_stage3(strategy="baseline", k=K_DEFAULT, questions=None, framework="ragas"):
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    return asyncio.run(_run_pipeline_async(strategy, k, questions, framework))
