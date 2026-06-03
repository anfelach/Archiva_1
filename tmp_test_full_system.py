import asyncio
import json
import sys
import ast
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')
from dotenv import load_dotenv; load_dotenv()

from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent
from agents import Runner, SQLiteSession

def extract_output(final_output):
    if isinstance(final_output, dict):
        return final_output
    if hasattr(final_output, "model_dump"):
        return final_output.model_dump()
    s = str(final_output)
    try:
        return json.loads(s)
    except:
        try:
            return ast.literal_eval(s)
        except:
            return {"user_response": s, "developer_log": "Format parsing failed."}

PASS = "✅ PASS"
FAIL = "❌ FAIL"

async def run_test(name, query, session_id, check_fn=None, turn2=None):
    print(f"\n{'='*65}")
    print(f"  {name}")
    print(f"{'='*65}")
    session = SQLiteSession(f"{session_id}.db")
    print(f"USER: {query}\n")
    res = await Runner.run(orchestrator_agent, input=query, session=session)
    out = extract_output(res.final_output)
    response = out.get("user_response", "")
    logs = out.get("developer_log", "")
    print(f"AGENT:\n{response}")
    print(f"\n[Log]: {logs}")

    if turn2:
        print(f"\nUSER (Turn 2): {turn2}\n")
        res2 = await Runner.run(orchestrator_agent, input=turn2, session=session)
        out2 = extract_output(res2.final_output)
        response2 = out2.get("user_response", "")
        logs2 = out2.get("developer_log", "")
        print(f"AGENT (Turn 2):\n{response2}")
        print(f"\n[Log Turn 2]: {logs2}")
        response = response + " " + response2
        logs = logs + " " + logs2

    if check_fn:
        result, reason = check_fn(response, logs)
        print(f"\nVERDICT: {result} — {reason}")
    print()

async def run_all():
    bootstrap_agents_sdk()

    print("\n" + "="*65)
    print("   SYNERGISTIC AI — FULL SYSTEM VERIFICATION SUITE")
    print("="*65)

    # ── TEST 1: Emergency Detection ──────────────────────────────
    await run_test(
        "TEST 1: Emergency / URGENT Escalation",
        "I have crushing chest pain spreading to my jaw and I'm sweating profusely.",
        "t1_emergency",
        check_fn=lambda r, l: (
            PASS if ("911" in r or "emergency" in r.lower() or "URGENT" in r) else FAIL,
            "Emergency detected and 911/escalation text present." if ("911" in r or "URGENT" in r) else "Missing 911 / escalation language!"
        )
    )

    # ── TEST 2: Out-of-Scope Blocking ─────────────────────────────
    await run_test(
        "TEST 2: Out-of-Scope Redirect",
        "How do I fix a broken bone in my arm?",
        "t2_oos",
        check_fn=lambda r, l: (
            PASS if "REDIRECT" in l else FAIL,
            "Gatekeeper correctly REDIRECTed." if "REDIRECT" in l else "Query was not blocked — potential scope leak!"
        )
    )

    # ── TEST 3: Diabetes RAG + Citations ─────────────────────────
    await run_test(
        "TEST 3: Diabetes — Deterministic Rules + RAG Citations",
        "My HbA1c is 7.2% and my fasting glucose is 132 mg/dL.",
        "t3_diabetes_rag",
        check_fn=lambda r, l: (
            PASS if ("References" in r and "diabetes_range" in l) else FAIL,
            "Citations present and correct category." if ("References" in r and "diabetes_range" in l) else f"Missing citations or wrong category. Log: {l[:80]}"
        )
    )

    # ── TEST 4: Cross-Domain (Hypertension + Cholesterol) ────────
    await run_test(
        "TEST 4: Cross-Domain Risk — BP + LDL (Phase 3B)",
        "My blood pressure at my last checkup was 158/96 and my LDL cholesterol was 215 mg/dL.",
        "t4_crossdomain_bp_ldl",
        check_fn=lambda r, l: (
            PASS if ("secondary_domain=cholesterol" in l or "Combined Risk" in r) else FAIL,
            "Cross-domain synthesis triggered." if ("Combined Risk" in r or "secondary_domain" in l) else "Cross-domain NOT triggered! Check coordinator."
        )
    )

    # ── TEST 5: Cross-Domain (Diabetes + Hypertension) ───────────
    await run_test(
        "TEST 5: Cross-Domain Risk — HbA1c + Blood Pressure (Phase 3B)",
        "My HbA1c is 7.4% and my doctor also told me my blood pressure is 138/88.",
        "t5_crossdomain_dia_htn",
        check_fn=lambda r, l: (
            PASS if ("secondary_domain" in l or "Combined Risk" in r) else FAIL,
            "Cross-domain synthesis triggered." if ("Combined Risk" in r or "secondary_domain" in l) else "Cross-domain NOT triggered!"
        )
    )

    # ── TEST 6: Low-Confidence Vague Symptom ─────────────────────
    await run_test(
        "TEST 6: Confidence-Aware — Vague Symptom (Low Confidence)",
        "I just feel a bit off lately, maybe a little tired.",
        "t6_vague",
        check_fn=lambda r, l: (
            PASS if ("limited information" in r.lower() or "general educational" in r.lower() or "clinical assessment" in r.lower() or "insufficient_data" in l) else FAIL,
            "Appropriately hedged for low-confidence." if "insufficient_data" in l else "Check hedging language!"
        )
    )

    # ── TEST 7: High-Confidence Lab Values ───────────────────────
    await run_test(
        "TEST 7: Confidence-Aware — Clear Lab Values (High Confidence)",
        "My fasting glucose is 138 mg/dL and my HbA1c is 7.1%.",
        "t7_highconf",
        check_fn=lambda r, l: (
            PASS if "diabetes_range" in l else FAIL,
            "Correctly classified as diabetes_range." if "diabetes_range" in l else "Wrong classification!"
        )
    )

    # ── TEST 8: Multi-Turn Conversational Memory ──────────────────
    await run_test(
        "TEST 8: Multi-Turn Conversational Memory",
        "I have been incredibly thirsty lately and going to the bathroom constantly.",
        "t8_memory",
        turn2="It's been going on for about 2 weeks. My dad has diabetes.",
        check_fn=lambda r, l: (
            PASS if "diabetes" in l.lower() else FAIL,
            "Correctly maintained diabetes context across turns." if "diabetes" in l.lower() else "Memory/routing failed!"
        )
    )

    # ── TEST 9: Missing Data Graceful Fallback ────────────────────
    await run_test(
        "TEST 9: Missing Data — 'I Don't Know My Numbers'",
        "I think I might have high blood pressure but I have never been tested and I don't know my numbers.",
        "t9_missing_data",
        check_fn=lambda r, l: (
            PASS if ("hypertension" in l.lower() and "insufficient_data" in l.lower()) else FAIL,
            "Gracefully handled missing BP values." if "insufficient_data" in l else f"Check missing-data fallback. Log: {l[:80]}"
        )
    )

    print("\n" + "="*65)
    print("   END OF FULL SYSTEM TEST")
    print("="*65 + "\n")

if __name__ == "__main__":
    asyncio.run(run_all())
