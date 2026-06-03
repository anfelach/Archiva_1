import asyncio, sys, json
sys.path.insert(0, '.')
from dotenv import load_dotenv; load_dotenv()
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent
from agents import Runner

async def test():
    bootstrap_agents_sdk()
    tests = [
        "I have been having bad headaches and dizziness lately",
        "I have yellowish deposits around my eyes and my legs hurt when walking",
    ]
    for q in tests:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        r = await Runner.run(orchestrator_agent, input=q)
        out = r.final_output
        if isinstance(out, dict):
            print("LOG:", out.get("developer_log", "")[:200])
            print("RESPONSE:", out.get("user_response", "")[:500])
        else:
            # parse string output
            try:
                import ast
                parsed = ast.literal_eval(str(out))
                print("LOG:", parsed.get("developer_log", "")[:200])
                print("RESPONSE:", parsed.get("user_response", "")[:500])
            except:
                print("RAW:", str(out)[:600])

asyncio.run(test())
