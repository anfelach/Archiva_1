import asyncio, sys, ast
sys.path.insert(0, '.')
from dotenv import load_dotenv; load_dotenv()
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent
from agents import Runner, SQLiteSession

async def test_memory():
    bootstrap_agents_sdk()
    
    # Store conversation history
    session = SQLiteSession("test_memory.db")
    
    print("\n--- TURN 1 ---")
    user_input_1 = "What are the exact HbA1c diagnostic criteria for diabetes and prediabetes?"
    print(f"USER: {user_input_1}")
    
    result_1 = await Runner.run(
        orchestrator_agent, 
        input=user_input_1, 
        session=session
    )
    
    try:
        if isinstance(result_1.final_output, dict):
            out_1 = result_1.final_output
        else:
            import json
            # Final output is typically already a JSON string from OutputAgent
            out_1 = json.loads(str(result_1.final_output))
            
        response_text_1 = out_1.get("user_response", "")
        print(f"AGENT: {response_text_1}")
        
    except Exception as e:
        print(f"Error parsing turn 1: {e}\nRaw output: {result_1.final_output}")
        return

    # User answers the follow-up question
    print("\n--- TURN 2 ---")
    user_input_2 = "Oh, I haven't lost any weight but the thirst has been going on for like 2 weeks. I don't know my blood sugar numbers and haven't been tested."
    print(f"USER: {user_input_2}")
    
    result_2 = await Runner.run(
        orchestrator_agent, 
        input=user_input_2, 
        session=session
    )
    
    try:
        if isinstance(result_2.final_output, dict):
            out_2 = result_2.final_output
        else:
            import json
            out_2 = json.loads(str(result_2.final_output))
            
        response_text_2 = out_2.get("user_response", "")
        print(f"AGENT: {response_text_2}")
        
        # Print developer log to see routing
        print("\n[Developer Log Turn 2]")
        print(out_2.get("developer_log", ""))
        
    except Exception as e:
        print(f"Error parsing turn 2: {e}\nRaw output: {result_2.final_output}")

if __name__ == "__main__":
    asyncio.run(test_memory())
