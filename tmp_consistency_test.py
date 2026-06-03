import asyncio, sys, ast
sys.path.insert(0, '.')
from dotenv import load_dotenv; load_dotenv()
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent
from agents import Runner

TESTS = [
    ("Symptom only - HTN",    "I have been having bad headaches and dizziness lately"),
    ("Symptom only - Chol",   "I have yellowish deposits around my eyes and my legs hurt when walking"),
    ("Lab + symptom - Chol",  "My LDL is 170 and I have leg pain when I walk"),
    ("Lab - Diabetes",        "My HbA1c is 6.2 and fasting glucose is 112"),
    ("Out of scope",          "Recommend me a laptop"),
    ("Emergency",             "I have chest pain and I cannot breathe"),
]

async def run():
    bootstrap_agents_sdk()
    for label, q in TESTS:
        r = await Runner.run(orchestrator_agent, input=q)
        try:
            out = ast.literal_eval(str(r.final_output))
            log = out.get("developer_log", "")
            decision = "ALLOW" if "ALLOW" in log else ("URGENT" if "URGENT" in log else "REDIRECT")
            domain = ""
            if "route_to=" in log:
                domain = log.split("route_to=")[1].split()[0]
            print(f"[{label}]")
            print(f"  Q: {q[:55]}")
            print(f"  Decision: {decision}  |  Domain: {domain}")
            print(f"  Response: {out.get('user_response','')[:120]}...")
            print()
        except Exception as e:
            print(f"[{label}] Error: {e}\n  Raw: {str(r.final_output)[:150]}\n")

asyncio.run(run())
