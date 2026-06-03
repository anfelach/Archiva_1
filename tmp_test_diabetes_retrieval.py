import asyncio
from dotenv import load_dotenv
load_dotenv()
from agents import Runner
from src.agents_sdk.agents.diabetes import diabetes_agent

async def run():
    res = await Runner.run(diabetes_agent, input='I have thirst and urination for 2 weeks')
    print("Evidence count:", len(res.data.evidence))
    for e in res.data.evidence:
        print(f"[{e.org}, {e.published_date}] {e.text[:50]}...")

if __name__ == "__main__":
    asyncio.run(run())
