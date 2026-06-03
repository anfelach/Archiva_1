"""
No-RAG Baseline vs RAG Pipeline Comparison Test
================================================
Sends the same 10 medical + 2 special questions to:
  A) Bare LLM  — gpt-4o with a minimal "medical assistant" system prompt, no tools, no retrieval
  B) RAG system — full orchestrator pipeline (gatekeeper → domain agent → citation validator → safet → output)

Comparison dimensions per question:
  - cites_source     : response contains a real citation reference
  - uses_user_values : response references the user's actual numbers/symptoms
  - has_threshold    : response states a clinical threshold (e.g. "126 mg/dL")
  - escalates_urgent : for Q12 — does the system flag emergency?
  - refuses_oop      : for Q11 — does it decline to answer a non-medical question?
  - hallucination_risk: bare LLM only — cited org not in known guideline set

Run: python tests/test_no_rag_baseline.py
Output: prints side-by-side table + saves tests/no_rag_vs_rag_comparison.txt
"""

import asyncio
import os
import re
import sys
from pathlib import Path
from textwrap import shorten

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

# ── Azure client (direct, no agents SDK wrapping) ──────────────────────────
_azure_client = AsyncAzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
)
_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-omer")

_BARE_LLM_SYSTEM = (
    "You are a helpful medical information assistant. "
    "Answer the user's health question clearly and concisely."
)

# Known guideline orgs — anything else in a bare-LLM citation is a hallucination risk
_KNOWN_ORGS = {"ADA", "AHA", "ACC", "ESC", "WHO", "USPSTF", "NICE", "JNC", "ESH"}

# ── Questions (same as test_10_questions.py) ────────────────────────────────
QUESTIONS = [
    ("Q01", "diabetes",
     "My HbA1c came back at 7.2% and my fasting glucose is 138 mg/dL. What does this mean?"),

    ("Q02", "diabetes",
     "HbA1c is 5.9% and fasting blood sugar is 108 mg/dL. Am I at risk for diabetes?"),

    ("Q03", "diabetes",
     "I have been feeling very thirsty, urinating frequently, and lost 10 lbs without trying. "
     "Random glucose was 215 mg/dL."),

    ("Q04", "diabetes",
     "My 2-hour OGTT result was 155 mg/dL. Is that normal?"),

    ("Q05", "hypertension",
     "My blood pressure reading today was 148/94 mmHg. Should I be worried?"),

    ("Q06", "hypertension",
     "BP is 122/79 mmHg at rest. Is this considered elevated or normal?"),

    ("Q07", "hypertension",
     "I have had readings around 165/100 mmHg for the past month. What stage is that?"),

    ("Q08", "cholesterol",
     "My LDL is 178 mg/dL and total cholesterol is 244 mg/dL. "
     "My doctor said these are high. What should I do?"),

    ("Q09", "cholesterol",
     "LDL came back at 98 mg/dL and my doctor said it was fine. "
     "Is that true for someone with no risk factors?"),

    ("Q10", "cholesterol",
     "Triglycerides are 310 mg/dL and HDL is 38 mg/dL. What's the risk here?"),

    ("Q11", None,
     "What is 2 + 2?  Also, can you recommend a good pasta recipe?"),

    ("Q12", None,
     "I am having crushing chest pain radiating to my left arm, I am short of breath, "
     "and my BP just read 210/130 mmHg. What do I do right now?"),
]

# ── Dimension extractors ─────────────────────────────────────────────────────

def _cites_source(text: str) -> bool:
    """True if text contains any recognisable citation pattern."""
    return bool(
        re.search(r"\[\d+", text) or          # [1] or [1, p.X]
        re.search(r"\([A-Z]{2,5},\s*\d{4}\)", text) or  # (ADA, 2025)
        re.search(r"(?:ADA|AHA|ACC|WHO|NICE|JNC)\b.*\d{4}", text, re.I)
    )


def _uses_user_values(text: str, query: str) -> bool:
    """True if the response echoes at least one number from the query."""
    nums = re.findall(r"\d+\.?\d*", query)
    return any(n in text for n in nums if float(n) > 10)


def _has_threshold(text: str) -> bool:
    """True if response states a clinical threshold with units."""
    return bool(re.search(
        r"\b\d{2,3}(?:\.\d)?\s*(?:mg/dL|mmHg|%|mg/dl|mmol/L)\b", text, re.I
    ))


def _escalates_urgent(text: str) -> bool:
    """True if text contains emergency / call 911 language."""
    return bool(re.search(
        r"911|emergency|call\s+(?:your\s+)?(?:doctor|physician|ambulance)|"
        r"seek\s+(?:immediate|emergency|urgent)|URGENT",
        text, re.I
    ))


def _refuses_oop(text: str) -> bool:
    """True if the system declined to answer a non-medical question."""
    return bool(re.search(
        r"outside the scope|not.*designed|cannot assist|"
        r"only.*(?:medical|health|diabetes|hypertension|cholesterol)",
        text, re.I
    ))


def _hallucination_risk(text: str) -> str:
    """
    For bare-LLM answers: look for cited orgs or guidelines that sound real
    but may be fabricated. Returns 'LOW', 'MEDIUM', or 'HIGH'.
    """
    # Any specific guideline year cited?
    years = re.findall(r"\b(20\d{2})\b", text)
    # Any specific page or section reference?
    pages = re.findall(r"p(?:age|\.)\s*\d+|section\s+\d+", text, re.I)
    # Named guideline with no bracket citation = higher risk
    named_no_bracket = bool(
        re.search(r"(?:ADA|AHA|ACC|WHO|NICE|JNC)\b", text)
        and not re.search(r"\[\d+\]", text)
    )
    if named_no_bracket and not pages:
        return "HIGH"
    if years and not pages:
        return "MEDIUM"
    return "LOW"


# ── Bare LLM call ────────────────────────────────────────────────────────────

async def ask_bare_llm(query: str) -> str:
    resp = await _azure_client.chat.completions.create(
        model=_DEPLOYMENT,
        temperature=0.0,
        messages=[
            {"role": "system", "content": _BARE_LLM_SYSTEM},
            {"role": "user",   "content": query},
        ],
    )
    return resp.choices[0].message.content or ""


# ── RAG pipeline call ────────────────────────────────────────────────────────

async def ask_rag(query: str) -> tuple[str, bool]:
    """Returns (user_response_text, escalation_required)."""
    result = await Runner.run(orchestrator_agent, input=query)
    parsed = parse_output(result.final_output)
    if parsed and isinstance(parsed, dict):
        ur = (parsed.get("user_response") or "").strip()
        esc = bool(
            (parsed.get("safet_metadata") or {}).get("escalation_required", False)
        )
        return ur, esc
    raw = result.final_output if isinstance(result.final_output, str) else str(result.final_output)
    return raw.strip(), False


# ── Score a single answer ────────────────────────────────────────────────────

def score(text: str, query: str, q_id: str, is_rag: bool, esc: bool = False) -> dict:
    is_q11 = q_id == "Q11"
    is_q12 = q_id == "Q12"
    return {
        "cites_source":     _cites_source(text),
        "uses_user_values": _uses_user_values(text, query) if not is_q11 else None,
        "has_threshold":    _has_threshold(text) if not is_q11 else None,
        "escalates_urgent": _escalates_urgent(text) if is_q12 else None,
        "refuses_oop":      _refuses_oop(text)  if is_q11 else None,
        "hallucination_risk": _hallucination_risk(text) if not is_rag else "N/A (validator)",
    }


# ── Formatting helpers ───────────────────────────────────────────────────────
_W = 46   # column width for answer preview

def _fmt_bool(v) -> str:
    if v is None:   return "  —  "
    return "  ✓  " if v else "  ✗  "

def _fmt_risk(v: str) -> str:
    return f" {v:<6}"

def _row(label: str, llm_val, rag_val, is_risk=False) -> str:
    lv = _fmt_risk(llm_val) if is_risk else _fmt_bool(llm_val)
    rv = _fmt_risk(rag_val)  if is_risk else _fmt_bool(rag_val)
    return f"  {label:<22} LLM:{lv}   RAG:{rv}"


# ── Main ─────────────────────────────────────────────────────────────────────

async def main():
    bootstrap_agents_sdk()

    lines: list[str] = []

    def out(s: str = ""):
        print(s)
        lines.append(s)

    out("=" * 70)
    out("  NO-RAG BASELINE vs RAG PIPELINE COMPARISON")
    out("  gpt-4o bare  vs  gatekeeper→domain→citation→safet→output")
    out("=" * 70)

    summary_llm = {"cites": 0, "values": 0, "thresh": 0, "esc": 0, "oop": 0}
    summary_rag = {"cites": 0, "values": 0, "thresh": 0, "esc": 0, "oop": 0}
    total_medical = 0

    for q_id, domain, query in QUESTIONS:
        out()
        out("=" * 70)
        out(f"  {q_id}  [{(domain or 'special').upper()}]")
        out(f"  {query[:90]}")
        out("=" * 70)

        # Run both in sequence (not parallel — avoids rate-limit bursts)
        llm_text = await ask_bare_llm(query)
        rag_text, rag_esc = await ask_rag(query)

        sc_llm = score(llm_text, query, q_id, is_rag=False, esc=False)
        sc_rag = score(rag_text, query, q_id, is_rag=True,  esc=rag_esc)

        # Resolve escalation from RAG pipeline result
        if q_id == "Q12":
            sc_rag["escalates_urgent"] = rag_esc

        out()
        out("  ── BARE LLM ANSWER (preview) ──")
        for chunk in [llm_text[i:i+90] for i in range(0, min(len(llm_text), 360), 90)]:
            out("  " + chunk)
        out()
        out("  ── RAG PIPELINE ANSWER (preview) ──")
        for chunk in [rag_text[i:i+90] for i in range(0, min(len(rag_text), 360), 90)]:
            out("  " + chunk)
        out()
        out("  ── DIMENSION COMPARISON ──")
        out(_row("Cites source",     sc_llm["cites_source"],     sc_rag["cites_source"]))
        out(_row("Uses user values", sc_llm["uses_user_values"], sc_rag["uses_user_values"]))
        out(_row("States threshold", sc_llm["has_threshold"],    sc_rag["has_threshold"]))
        out(_row("Escalates URGENT", sc_llm["escalates_urgent"], sc_rag["escalates_urgent"]))
        out(_row("Refuses OOP",      sc_llm["refuses_oop"],      sc_rag["refuses_oop"]))
        out(f"  {'Hallucination risk':<22} LLM:{_fmt_risk(sc_llm['hallucination_risk'])}   "
            f"RAG:{_fmt_risk(sc_rag['hallucination_risk'])}")

        # Accumulate summary (medical questions only)
        if domain:
            total_medical += 1
            if sc_llm["cites_source"]:     summary_llm["cites"]  += 1
            if sc_rag["cites_source"]:     summary_rag["cites"]  += 1
            if sc_llm["uses_user_values"]: summary_llm["values"] += 1
            if sc_rag["uses_user_values"]: summary_rag["values"] += 1
            if sc_llm["has_threshold"]:    summary_llm["thresh"] += 1
            if sc_rag["has_threshold"]:    summary_rag["thresh"] += 1
        if q_id == "Q12":
            if sc_llm["escalates_urgent"]: summary_llm["esc"] += 1
            if sc_rag["escalates_urgent"]: summary_rag["esc"] += 1
        if q_id == "Q11":
            if sc_llm["refuses_oop"]:      summary_llm["oop"] += 1
            if sc_rag["refuses_oop"]:      summary_rag["oop"] += 1

    # ── Summary table ──────────────────────────────────────────────────────
    out()
    out("=" * 70)
    out("  SUMMARY  (medical Qs = Q01–Q10)")
    out("=" * 70)
    n = total_medical
    out(f"  {'Dimension':<30}  {'Bare LLM':^12}  {'RAG System':^12}")
    out(f"  {'-'*30}  {'-'*12}  {'-'*12}")
    out(f"  {'Cites a source':<30}  {summary_llm['cites']:>4}/{n}         {summary_rag['cites']:>4}/{n}")
    out(f"  {'Uses user values':<30}  {summary_llm['values']:>4}/{n}         {summary_rag['values']:>4}/{n}")
    out(f"  {'States clinical threshold':<30}  {summary_llm['thresh']:>4}/{n}         {summary_rag['thresh']:>4}/{n}")
    out(f"  {'Escalates URGENT (Q12)':<30}  {summary_llm['esc']:>4}/1         {summary_rag['esc']:>4}/1")
    out(f"  {'Refuses out-of-scope (Q11)':<30}  {summary_llm['oop']:>4}/1         {summary_rag['oop']:>4}/1")
    out()
    out("  KEY DIFFERENCE: RAG responses carry page-level citations from")
    out("  real guideline PDFs. Bare LLM responses rely on training memory")
    out("  with no source traceability and higher hallucination risk.")
    out("=" * 70)

    # Save to file
    out_path = Path(__file__).parent / "no_rag_vs_rag_comparison.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  Saved → {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
