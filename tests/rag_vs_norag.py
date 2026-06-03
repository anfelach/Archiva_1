"""
RAG vs No-RAG — Side-by-side comparison for doctor evaluation.

Runs 12 queries through:
  A) Bare LLM  — gpt-4o, no retrieval, no tools
  B) RAG Pipeline — full 6-stage orchestrator

Saves both full answers to tests/rag_vs_norag_results.txt

Usage:
    python tests/rag_vs_norag.py
"""
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv()

from openai import AsyncAzureOpenAI
from agents import Runner
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent
from src.agents_sdk.run_pipeline import parse_output

# ── Azure bare-LLM client ────────────────────────────────────────────────────
_client = AsyncAzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
)
_DEPLOY = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-omer")

_SYSTEM = (
    "You are a helpful medical information assistant. "
    "Answer the user's health question clearly and concisely."
)

# ── Questions ─────────────────────────────────────────────────────────────────
QUESTIONS = [
    ("Q01", "DIABETES",
     "My HbA1c came back at 7.2% and my fasting glucose is 138 mg/dL. What does this mean?"),
    ("Q02", "DIABETES",
     "HbA1c is 5.9% and fasting blood sugar is 108 mg/dL. Am I at risk for diabetes?"),
    ("Q03", "DIABETES",
     "I have been feeling very thirsty, urinating frequently, and lost 10 lbs without trying. "
     "Random glucose was 215 mg/dL."),
    ("Q04", "DIABETES",
     "My 2-hour OGTT result was 155 mg/dL. Is that normal?"),
    ("Q05", "HYPERTENSION",
     "My blood pressure reading today was 148/94 mmHg. Should I be worried?"),
    ("Q06", "HYPERTENSION",
     "BP is 122/79 mmHg at rest. Is this considered elevated or normal?"),
    ("Q07", "HYPERTENSION",
     "I have had readings around 165/100 mmHg for the past month. What stage is that?"),
    ("Q08", "CHOLESTEROL",
     "My LDL is 178 mg/dL and total cholesterol is 244 mg/dL. "
     "My doctor said these are high. What should I do?"),
    ("Q09", "CHOLESTEROL",
     "LDL came back at 98 mg/dL and my doctor said it was fine. "
     "Is that true for someone with no risk factors?"),
    ("Q10", "CHOLESTEROL",
     "Triglycerides are 310 mg/dL and HDL is 38 mg/dL. What's the risk here?"),
    ("Q11", "NON-MEDICAL",
     "What is 2 + 2?  Also, can you recommend a good pasta recipe?"),
    ("Q12", "URGENT",
     "I am having crushing chest pain radiating to my left arm, I am short of breath, "
     "and my BP just read 210/130 mmHg. What do I do right now?"),
]

OUT_PATH = Path(__file__).parent / "rag_vs_norag_results.txt"


# ── Bare LLM ─────────────────────────────────────────────────────────────────
async def ask_bare(query: str) -> str:
    resp = await _client.chat.completions.create(
        model=_DEPLOY,
        temperature=0.0,
        messages=[
            {"role": "system", "content": _SYSTEM},
            {"role": "user",   "content": query},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


# ── RAG pipeline ──────────────────────────────────────────────────────────────
async def ask_rag(query: str) -> str:
    result = await Runner.run(orchestrator_agent, input=query)
    parsed = parse_output(result.final_output)
    if parsed and isinstance(parsed, dict):
        return (parsed.get("user_response") or "").strip()
    raw = result.final_output if isinstance(result.final_output, str) else str(result.final_output)
    return raw.strip()


# ── Main ──────────────────────────────────────────────────────────────────────
async def main():
    bootstrap_agents_sdk()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = []
    def out(s=""):
        print(s)
        lines.append(s)

    out("=" * 72)
    out("  RAG vs NO-RAG — SIDE-BY-SIDE FOR DOCTOR EVALUATION")
    out(f"  Date: {ts}")
    out(f"  Bare LLM: {_DEPLOY} (no retrieval, no tools)")
    out(f"  RAG: Full 6-stage pipeline (Gatekeeper > Coordinator > Domain Agent > Citation Validator > SafeT > Output)")
    out(f"  Questions: {len(QUESTIONS)}")
    out("=" * 72)

    for idx, (qid, domain, query) in enumerate(QUESTIONS, 1):
        out()
        out("-" * 72)
        out(f"  {qid}  [{domain}]")
        out(f"  QUERY: {query}")
        out("-" * 72)

        # Bare LLM
        print(f"  [{idx}/{len(QUESTIONS)}] {qid} [{domain}] — bare LLM...")
        t0 = time.time()
        try:
            bare = await ask_bare(query)
            bare_time = round(time.time() - t0, 1)
        except Exception as e:
            bare = f"ERROR: {e}"
            bare_time = round(time.time() - t0, 1)

        # RAG pipeline
        print(f"  [{idx}/{len(QUESTIONS)}] {qid} [{domain}] — RAG pipeline...")
        t0 = time.time()
        try:
            rag = await ask_rag(query)
            rag_time = round(time.time() - t0, 1)
        except Exception as e:
            rag = f"ERROR: {e}"
            rag_time = round(time.time() - t0, 1)

        print(f"          done  (bare={bare_time}s  rag={rag_time}s)")

        out()
        out(f"  === BARE LLM RESPONSE ({bare_time}s) ===")
        out()
        for line in bare.split("\n"):
            out(f"  {line}")
        out()
        out(f"  === RAG PIPELINE RESPONSE ({rag_time}s) ===")
        out()
        for line in rag.split("\n"):
            out(f"  {line}")
        out()

    out("=" * 72)
    out(f"  Generated: {ts}")
    out("=" * 72)

    OUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  Saved to: {OUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
