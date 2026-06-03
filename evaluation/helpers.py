"""
Thin re-export layer. Imports battle-tested helpers from tests/evaluate_ragas.py
and src/agents_sdk/ so the evaluation module shares caches and avoids rewriting code.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ── From tests/evaluate_ragas.py ─────────────────────────────────────────────
from tests.evaluate_ragas import (
    build_ragas_judge,
    retrieve_contexts,
    run_domain_agent_only,
    run_pipeline_query,
    _extract_score,
    _load_faiss,
    _embed_query,
    get_reranker,
)

# ── From src/agents_sdk/ ─────────────────────────────────────────────────────
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.run_pipeline import parse_output
from src.agents_sdk.agents.orchestrator import orchestrator_agent

# ── RAGAS imports (re-export for convenience) ────────────────────────────────
from ragas import evaluate as ragas_evaluate
from datasets import Dataset


def safe_mean(values):
    """NaN-safe averaging."""
    clean = [v for v in values if v is not None and v == v]
    return sum(clean) / len(clean) if clean else float("nan")


def clean_response_for_eval(text: str) -> str:
    """Strip formatting noise so RAGAS only scores the core medical content."""
    # Remove the references block and everything after it
    text = re.split(r"---\s*References\s*---", text, flags=re.IGNORECASE)[0]

    # Remove safety disclaimer
    text = re.sub(
        r"This information is educational and not a substitute.*$",
        "", text, flags=re.IGNORECASE | re.MULTILINE,
    )

    # Remove inline citations like [1], [1, p.13], [2, p.48]
    text = re.sub(r"\[\d+(?:,\s*p\.\s*\d+)?\]", "", text)

    # Remove markdown section headers (e.g. **Key Findings**, **Next Steps**)
    text = re.sub(r"^\s*\*\*[A-Za-z ]+\*\*\s*$", "", text, flags=re.MULTILINE)

    # Remove follow-up questions the model appends
    text = re.sub(
        r"(To help me better understand|Do you have any|Could you (?:provide|share|tell)).*$",
        "", text, flags=re.IGNORECASE | re.DOTALL,
    )

    # Collapse extra whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── DeepEval (lazy imports — only loaded when --framework deepeval/both) ────
def get_deepeval_judge():
    from evaluation.deepeval_judge import build_deepeval_judge
    return build_deepeval_judge()

def get_deepeval_test_case(*args, **kwargs):
    from evaluation.deepeval_judge import build_deepeval_test_case
    return build_deepeval_test_case(*args, **kwargs)

def get_deepeval_runner():
    from evaluation.deepeval_judge import run_deepeval_metrics
    return run_deepeval_metrics
