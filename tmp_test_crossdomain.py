import asyncio, json, sys, ast
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')
from dotenv import load_dotenv; load_dotenv()

from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent
from agents import Runner, SQLiteSession

def extract(final_output):
    if isinstance(final_output, dict):
        return final_output
    if hasattr(final_output, 'model_dump'):
        return final_output.model_dump()
    s = str(final_output)
    try:
        return json.loads(s)
    except:
        try:
            return ast.literal_eval(s)
        except:
            return {"user_response": s, "developer_log": "parse failed"}

async def run():
    bootstrap_agents_sdk()

    tests = [
        # Test 1: Cross-Domain (Hypertension + Cholesterol)
        (
            "Cross-Domain: BP + LDL",
            "My blood pressure was 158/96 at my last checkup, and my LDL came back at 215 mg/dL."
        ),
        # Test 2: Cross-Domain (Diabetes + Hypertension)
        (
            "Cross-Domain: HbA1c + BP",
            "My HbA1c is 7.4% and my doctor also said my blood pressure is slightly elevated at 135/88."
        ),
        # Test 3: Low confidence (vague, no labs)
        (
            "Low Confidence: Vague Symptom Only",
            "I just feel a bit tired sometimes, not sure what's wrong."
        ),
        # Test 4: High confidence (clear lab values)
        (
            "High Confidence: Clear Lab Values",
            "My fasting glucose came back at 138 mg/dL and my HbA1c is 7.1%."
        ),
    ]

    for name, query in tests:
        print(f"\n{'='*60}")
        print(f"TEST: {name}")
        print(f"USER: {query}")
        print('='*60)
        session = SQLiteSession(f"test_{name[:10].replace(' ','_').lower()}.db")
        result = await Runner.run(orchestrator_agent, input=query, session=session)
        out = extract(result.final_output)
        print(f"\nAGENT:\n{out.get('user_response', '')}")
        print(f"\n[Logs]: {out.get('developer_log', '')}")

if __name__ == "__main__":
    asyncio.run(run())
