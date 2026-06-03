import asyncio
import json
import sys
sys.path.insert(0, '.')
# Force UTF-8 for Windows console
sys.stdout.reconfigure(encoding='utf-8')
from dotenv import load_dotenv; load_dotenv()

from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent
from agents import Runner, SQLiteSession

async def run_domain_tests():
    bootstrap_agents_sdk()
    
    # We will test one factual query per domain to prove citations work for all 3
    tests = [
        ("Diabetes Test", "What are the exact HbA1c and fasting glucose thresholds for diagnosing diabetes?"),
        ("Hypertension Test", "According to the guidelines, what blood pressure measurements correspond to Stage 1 Hypertension vs Stage 2?"),
        ("Cholesterol Test", "At what LDL-C level is a high-intensity statin immediately recommended without calculating 10-year ASCVD risk?")
    ]

    for test_name, query in tests:
        session = SQLiteSession(f"test_{test_name.replace(' ', '_').lower()}.db")
        print(f"\n{'='*50}")
        print(f"--- RUNNING: {test_name} ---")
        print(f"USER: {query}")
        print(f"{'='*50}\n")
        
        result = await Runner.run(
            orchestrator_agent, 
            input=query, 
            session=session
        )
        
        try:
            if isinstance(result.final_output, dict):
                out = result.final_output
            else:
                out = json.loads(str(result.final_output))
                
            response_text = out.get("user_response", "")
            print(f"AGENT:\n{response_text}\n")
            
        except Exception as e:
            print(f"Error parse: {e}\nRaw output: {result.final_output}")

if __name__ == "__main__":
    asyncio.run(run_domain_tests())
