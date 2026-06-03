import os
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

INDEX_ROOT = ROOT / "index"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

AZURE_OAI_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OAI_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
AZURE_EMB_KEY = os.getenv("AZURE_EMBEDDING_API_KEY")
AZURE_EMB_ENDPOINT = os.getenv("AZURE_EMBEDDING_ENDPOINT")
AZURE_EMB_VERSION = os.getenv("AZURE_EMBEDDING_API_VERSION", "2024-02-01")
AZURE_EMB_DEPLOY = os.getenv("AZURE_EMBEDDING_DEPLOYMENT", "text-embedding-3-large-omer")
AZURE_CHAT_DEPLOY = (
    os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
    or os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-omer")
)

RATE_LIMIT_SLEEP = 15
K_DEFAULT = 6
K_SWEEP_VALUES = [3, 4, 5, 6, 8, 10]

STRATEGIES = [
    "baseline",
    "llm_filter",
    "threshold",
    "hybrid",
    "cross_encoder",
    "hyde",
    "soft_llm_filter",
]

FRAMEWORKS = ["ragas", "deepeval", "both"]

DEEPEVAL_CSV_FIELDS = [
    "de_faithfulness", "de_answer_relevancy",
    "de_ctx_precision", "de_ctx_recall",
    "de_hallucination",
    "de_faithfulness_reason", "de_answer_relevancy_reason",
    "de_ctx_precision_reason", "de_ctx_recall_reason",
    "de_hallucination_reason",
]

CSV_FIELDNAMES = [
    "stage", "domain", "category", "question_id", "question",
    "context_precision", "context_recall", "faithfulness", "answer_relevancy",
] + DEEPEVAL_CSV_FIELDS

PIPELINE_CSV_FIELDNAMES = CSV_FIELDNAMES + [
    "routing_correct", "has_citations", "safety_modified",
    "escalation_triggered", "latency_seconds",
]
