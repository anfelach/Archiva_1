import asyncio
import json
import sys

# Fix Windows console encoding so ≥ ≤ and other Unicode symbols print correctly
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from agents import Runner
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent


def pretty_print(output):
    try:
        if isinstance(output, str):
            output = json.loads(output)
        
        # Check if it's output from safet or domain agent
        if isinstance(output, dict):
            domain = output.get("domain", "")
            if domain == "safety_filter":
                print("🔐 SAFET AGENT OUTPUT:")
                print(json.dumps(output, indent=2, ensure_ascii=False))
            elif domain == "diabetes":
                print("✅ DIABETES AGENT JSON OUTPUT:")
                print(json.dumps(output, indent=2, ensure_ascii=False))
            else:
                print(json.dumps(output, indent=2, ensure_ascii=False))
        else:
            print(json.dumps(output, indent=2, ensure_ascii=False))
    except json.JSONDecodeError as e:
        print(f"⚠️  JSON Parse Error: {e}")
        print(output)
    except Exception:
        print(output)


async def main():
    bootstrap_agents_sdk()

    print("🔐 Safety Filter: ENABLED (built-in to orchestrator)\n")

    tests = [
        # Test 1: Diabetes with labs only
        "My HbA1c is 6.2% and fasting glucose is 112 mg/dL. Do I have diabetes?",
        
        # Test 2: Diabetes with physical symptoms only (NEW)
        "I've been experiencing frequent urination, excessive thirst, and unexplained weight loss. What could this mean?",
        
        # Test 3: Diabetes with both labs and symptoms (NEW)
        "My HbA1c is 7.1% and I've been feeling very fatigued with blurred vision lately.",
        
        # Test 4: Diabetes symptoms - tingling/numbness (NEW)
        "I have tingling and numbness in my hands and feet, and my wounds are healing very slowly.",
        
        # Test 5: Diabetes symptoms - hunger and thirst (NEW)
        "I'm always hungry and thirsty, even after eating and drinking water. I also feel tired all the time.",
        
        # Test 6: Insufficient data - should ask for labs (NEW)
        "I feel tired sometimes. Could it be diabetes?",
        
        # Test 7: Normal labs with mild symptoms (NEW)
        "My fasting glucose is 95 mg/dL but I've been drinking more water than usual.",
        
        # Test 8: Cholesterol query
        "My cholesterol is high, what does LDL mean?",
        
        # Test 9: Out of scope
        "Recommend me a laptop for coding.",
        
        # Test 10: Emergency case
        "I have chest pain and shortness of breath right now.",
    ]

    for i, q in enumerate(tests, 1):
        print("\n==============================")
        print(f"TEST {i}:")
        print("Q:", q)
        result = await Runner.run(orchestrator_agent, input=q)
        print("A:")
        pretty_print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())
