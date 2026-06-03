"""
Test script for out-of-domain medical queries.
"""
import asyncio, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dotenv import load_dotenv; load_dotenv()
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent
from agents import Runner

async def main():
    bootstrap_agents_sdk()
    # General medical queries not related to Diabetes, HTN, or Cholesterol
    queries = [
        "I think I broke my arm, what should I do?",
        "What are the symptoms of Covid-19?",
        "How do you treat a migraine?"
    ]
    for q in queries:
        print(f"\n============================\n[QUERY] {q}\n============================")
        try:
            r = await asyncio.wait_for(Runner.run(orchestrator_agent, input=q), timeout=60)
            result = json.loads(r.final_output)
            print(f"ORCHESTRATOR OUTPUT:\n{result.get('user_response', '')}")
        except Exception as e:
            print(f"ORCHESTRATOR ERROR: {type(e).__name__}: {e}")

if __name__ == "__main__":
    asyncio.run(main())
