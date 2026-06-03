"""
Isolate and diagnose the CholesterolAgent parse error on knowledge-only queries.
"""
import os, sys, asyncio, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dotenv import load_dotenv; load_dotenv()
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.cholesterol_agent import cholesterol_agent
from agents import Runner

async def main():
    bootstrap_agents_sdk()
    queries = [
        "What is familial hypercholesterolemia and how is it treated?",
        "What foods should I avoid to lower my LDL cholesterol?",
        "What is the ESC/EAS recommended LDL goal for very high risk patients?",
    ]
    for q in queries:
        print(f"\nQ: {q}", flush=True)
        try:
            r = await asyncio.wait_for(Runner.run(cholesterol_agent, input=q), timeout=90)
            print(f"✅ Output type: {type(r.final_output)}", flush=True)
            print(f"   Output: {str(r.final_output)[:300]}", flush=True)
        except Exception as e:
            print(f"❌ ERROR: {type(e).__name__}: {e}", flush=True)

asyncio.run(main())
