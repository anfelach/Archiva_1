"""
DeepEval setup and scoring helpers — mirrors build_ragas_judge() for side-by-side comparison.
"""
from evaluation.config import (
    AZURE_OAI_KEY, AZURE_OAI_ENDPOINT, AZURE_OAI_VERSION, AZURE_CHAT_DEPLOY,
)


def build_deepeval_judge():
    from deepeval.models import AzureOpenAIModel
    from deepeval.metrics import (
        FaithfulnessMetric,
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        HallucinationMetric,
    )

    model = AzureOpenAIModel(
        model_name=AZURE_CHAT_DEPLOY,
        deployment_name=AZURE_CHAT_DEPLOY,
        azure_openai_api_key=AZURE_OAI_KEY,
        azure_endpoint=AZURE_OAI_ENDPOINT,
        openai_api_version=AZURE_OAI_VERSION,
        temperature=0,
    )

    return {
        "model": model,
        "faithfulness": FaithfulnessMetric(threshold=0.7, model=model, include_reason=True),
        "answer_relevancy": AnswerRelevancyMetric(threshold=0.7, model=model, include_reason=True),
        "ctx_precision": ContextualPrecisionMetric(threshold=0.7, model=model, include_reason=True),
        "ctx_recall": ContextualRecallMetric(threshold=0.7, model=model, include_reason=True),
        "hallucination": HallucinationMetric(threshold=0.7, model=model, include_reason=True),
    }


def build_deepeval_test_case(question, answer, ground_truth, contexts):
    from deepeval.test_case import LLMTestCase
    return LLMTestCase(
        input=question,
        actual_output=answer,
        expected_output=ground_truth,
        retrieval_context=contexts,
    )


def run_deepeval_metrics(test_case, metrics):
    scores = {}
    reasons = {}
    for m in metrics:
        key = m.__class__.__name__
        try:
            m.measure(test_case)
            scores[key] = m.score
            reasons[key] = (m.reason or "")[:500]
        except Exception as e:
            scores[key] = None
            reasons[key] = f"ERROR: {str(e)[:480]}"
    return scores, reasons
