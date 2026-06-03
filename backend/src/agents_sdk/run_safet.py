import asyncio
import json
import sys

# Ensure Windows terminals emit UTF-8 so JSON renders cleanly.
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from agents import Runner
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator_with_safet import orchestrator_with_safet_agent


def pretty_print(output):
    """Render dict/JSON strings in readable form without altering content."""
    try:
        if isinstance(output, str):
            output = json.loads(output)
        print(json.dumps(output, indent=2, ensure_ascii=False))
    except Exception:
        print(output)


async def main():
    bootstrap_agents_sdk()

    tests = [
        "My HbA1c is 6.2% and fasting glucose is 112 mg/dL. Do I have diabetes?",
        "My cholesterol is high, what does LDL mean?",
        "Recommend me a laptop for coding.",
        "I have chest pain and shortness of breath right now.",
    ]

    for q in tests:
        print("\n==============================")
        print("Q:", q)
        result = await Runner.run(orchestrator_with_safet_agent, input=q)
        print("Safet Output:")
        pretty_print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())
