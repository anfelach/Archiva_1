import os, asyncio, json, sys, re
sys.path.insert(0, os.path.abspath('.'))
from dotenv import load_dotenv; load_dotenv()
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent
from agents import Runner

async def get():
    bootstrap_agents_sdk()
    query = 'My fasting glucose is 128 mg/dL and HbA1c is 7.2%. What is my diagnosis and target?'
    r = await Runner.run(orchestrator_agent, input=query)
    text = str(r.final_output)
    try:
        sys_out = json.loads(text)
        ans = sys_out.get('user_response', '')
    except Exception as e:
        print('JSON ERROR:', e)
        match = re.search(r'"user_response":\s*"(.*?)"(?:\s*,\s*"safet_metadata"|\s*\})', text, re.DOTALL)
        if match:
             ans = match.group(1).replace('\\n', '\n').replace('\\"', '\"')
        else:
             ans = "Failed to parse API text."
             
    with open('tmp_system_format3.txt', 'w', encoding='utf-8') as f:
        f.write(ans)

asyncio.run(get())
