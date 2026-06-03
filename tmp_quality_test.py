import asyncio, json, ast, sys
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')
from dotenv import load_dotenv; load_dotenv()
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent
from agents import Runner, SQLiteSession

def extract(o):
    if isinstance(o, dict): return o
    if hasattr(o, 'model_dump'): return o.model_dump()
    s = str(o)
    try: return json.loads(s)
    except:
        try: return ast.literal_eval(s)
        except: return {'user_response': s}

async def run(q, sid):
    session = SQLiteSession(sid)
    res = await Runner.run(orchestrator_agent, input=q, session=session)
    out = extract(res.final_output)
    print(f"USER: {q}")
    print(f"\nAGENT:\n{out.get('user_response', str(out))}")
    print(f"\n[Log]: {out.get('developer_log','')}")

async def main():
    bootstrap_agents_sdk()
    tests = [
        ("My HbA1c is 7.4% and my blood pressure is 138/88.", "qtest1.db"),
        ("My LDL cholesterol is 215 mg/dL.", "qtest2.db"),
        ("I just feel a bit tired lately.", "qtest3.db"),
        ("My fasting glucose is 132 mg/dL and blood pressure is 145/92.", "qtest4.db"),
    ]
    for q, sid in tests:
        print("="*60)
        await run(q, sid)
        print()

asyncio.run(main())
