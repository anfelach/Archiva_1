"""
Test script specifically for the diabetes agent with symptom handling.
Run this to test individual queries or all at once.
"""
import asyncio
import json
import sys

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from agents import Runner
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent


def pretty_print(output):
    """Pretty print JSON output"""
    try:
        if isinstance(output, str):
            output = json.loads(output)
        print(json.dumps(output, indent=2, ensure_ascii=False))
    except Exception:
        print(output)


async def test_single_query(query: str):
    """Test a single query"""
    bootstrap_agents_sdk()
    print("\n" + "="*60)
    print("QUERY:", query)
    print("="*60)
    result = await Runner.run(orchestrator_agent, input=query)
    print("\nRESULT:")
    pretty_print(result.final_output)
    print("\n" + "="*60)
    
    # Parse and display key fields if it's diabetes output
    try:
        if isinstance(result.final_output, str):
            output = json.loads(result.final_output)
        else:
            output = result.final_output
            
        if isinstance(output, dict) and output.get("domain") == "diabetes":
            print("\n📊 DIABETES ANALYSIS:")
            print(f"  Domain: {output.get('domain')}")
            print(f"  Category: {output.get('screening_category')}")
            
            if output.get('parsed_symptoms'):
                print(f"\n  🩺 Symptoms Detected:")
                for symptom in output['parsed_symptoms']:
                    print(f"    - {symptom}")
            
            if output.get('parsed_labs', {}).get('hba1c_percent'):
                print(f"\n  🧪 Labs:")
                labs = output['parsed_labs']
                if labs.get('hba1c_percent'):
                    print(f"    - HbA1c: {labs['hba1c_percent']}%")
                if labs.get('fasting_glucose_mgdl'):
                    print(f"    - Fasting Glucose: {labs['fasting_glucose_mgdl']} mg/dL")
            
            if output.get('recommendations'):
                print(f"\n  💡 Recommendations:")
                for rec in output['recommendations']:
                    print(f"    - {rec}")
            
            if output.get('questions_to_confirm'):
                print(f"\n  ❓ Follow-up Questions:")
                for q in output['questions_to_confirm']:
                    print(f"    - {q}")
    except Exception as e:
        print(f"\n(Could not parse detailed output: {e})")


async def test_all_diabetes_scenarios():
    """Test all diabetes-related scenarios"""
    bootstrap_agents_sdk()
    
    scenarios = {
        "1️⃣ Classic Diabetes Symptoms (No Labs)": 
            "I've been experiencing frequent urination, excessive thirst, and unexplained weight loss over the past few weeks.",
        
        "2️⃣ Prediabetes Labs + Fatigue": 
            "My recent blood test showed HbA1c of 6.0% and fasting glucose of 105 mg/dL. I also feel tired all the time.",
        
        "3️⃣ Diabetes Range Labs + Vision Issues": 
            "My HbA1c came back at 7.5% and I've noticed my vision has been blurry lately.",
        
        "4️⃣ Neuropathy Symptoms": 
            "I have tingling and numbness in my feet and hands. My cuts also take forever to heal.",
        
        "5️⃣ Polyuria & Polydipsia": 
            "I'm constantly thirsty and need to urinate every hour, even at night. I'm also very hungry.",
        
        "6️⃣ Vague Symptoms (Should Ask Questions)": 
            "I've been feeling tired and drinking more water lately. Could this be diabetes?",
        
        "7️⃣ Normal Labs (Should Reassure)": 
            "My fasting glucose is 92 mg/dL and HbA1c is 5.2%. Should I be concerned?",
        
        "8️⃣ High Random Glucose + Symptoms": 
            "I checked my blood sugar and it was 210 mg/dL. I've also been losing weight without trying.",
        
        "9️⃣ Multiple Symptoms": 
            "I have frequent infections, dry skin, blurred vision, and I'm always thirsty and tired.",
        
        "🔟 Borderline Labs": 
            "My fasting glucose is 125 mg/dL. What should I do?",
    }
    
    for title, query in scenarios.items():
        print("\n\n" + "="*70)
        print(f"{title}")
        print("="*70)
        print(f"Query: {query}")
        print("-"*70)
        
        result = await Runner.run(orchestrator_agent, input=query)
        
        # Try to parse the JSON
        try:
            if isinstance(result.final_output, str):
                output = json.loads(result.final_output)
            else:
                output = result.final_output
            
            # Show it's valid JSON
            print("✅ VALID JSON RESPONSE")
            
            if isinstance(output, dict) and output.get("domain") == "diabetes":
                print(f"\n📊 Summary:")
                print(f"  • Domain: {output.get('domain')}")
                print(f"  • Category: {output.get('screening_category')}")
                print(f"  • Symptoms Detected: {len(output.get('parsed_symptoms', []))}")
                print(f"  • Recommendations: {len(output.get('recommendations', []))}")
                
                if output.get('parsed_symptoms'):
                    print(f"\n  🩺 Symptoms:")
                    for symptom in output['parsed_symptoms']:
                        print(f"    - {symptom}")
                
                if output.get('recommendations'):
                    print(f"\n  💡 Top Recommendations:")
                    for rec in output['recommendations'][:3]:
                        print(f"    - {rec}")
                
                # Show compact JSON
                print(f"\n  📄 JSON Preview (first 300 chars):")
                json_str = json.dumps(output, ensure_ascii=False)
                print(f"    {json_str[:300]}...")
            else:
                print("Response:", json.dumps(output, indent=2))
                
        except json.JSONDecodeError as e:
            print(f"❌ JSON Parse Error: {e}")
            print(f"   Position: {e.pos}")
            print(f"   First 300 chars: {result.final_output[:300]}")
        except Exception as e:
            print(f"❌ Error: {type(e).__name__}: {e}")
            print(f"   Output type: {type(result.final_output)}")
            if hasattr(result.final_output, '__dict__'):
                print(f"   Output: {result.final_output}")
            else:
                print(f"   First 300 chars: {str(result.final_output)[:300]}")


async def interactive_mode():
    """Interactive testing mode"""
    bootstrap_agents_sdk()
    print("\n" + "="*60)
    print("🩺 DIABETES AGENT INTERACTIVE TEST MODE")
    print("="*60)
    print("Enter your query (or 'quit' to exit):")
    
    while True:
        try:
            query = input("\n💬 You: ").strip()
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not query:
                continue
            
            result = await Runner.run(orchestrator_agent, input=query)
            print("\n🤖 Agent:")
            pretty_print(result.final_output)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


async def main():
    """Main entry point"""
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
        
        if mode == "all":
            await test_all_diabetes_scenarios()
        elif mode == "interactive" or mode == "i":
            await interactive_mode()
        else:
            # Treat as a direct query
            query = " ".join(sys.argv[1:])
            await test_single_query(query)
    else:
        print("\n🩺 Diabetes Agent Test Suite")
        print("\nUsage:")
        print("  python -m src.agents_sdk.test_diabetes_symptoms all")
        print("      → Run all test scenarios")
        print("\n  python -m src.agents_sdk.test_diabetes_symptoms interactive")
        print("      → Interactive mode")
        print("\n  python -m src.agents_sdk.test_diabetes_symptoms \"your query here\"")
        print("      → Test a single query")
        print("\nRunning default test scenarios...\n")
        await test_all_diabetes_scenarios()


if __name__ == "__main__":
    asyncio.run(main())
