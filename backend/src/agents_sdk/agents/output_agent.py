import os
from agents import Agent
from pydantic import BaseModel

AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-omer")


class OutputAgentResponse(BaseModel):
    formatted_output: str


output_agent = Agent(
    name="OutputAgent",
    model=AZURE_DEPLOYMENT,
    output_type=OutputAgentResponse,
    instructions=(
        "You are a pass-through formatter. You receive a JSON string (SafetAgentOut).\n"
        "Your output must be EXACTLY the text found in the 'final_message' field of that JSON — nothing more, nothing less.\n\n"
        "Steps:\n"
        "1. Parse the JSON input.\n"
        "2. Extract the value of 'final_message'.\n"
        "3. Set formatted_output = that exact value, with no modifications.\n\n"
        "ABSOLUTE RULES:\n"
        "- Do NOT rephrase, summarize, or rewrite any part of final_message.\n"
        "- Do NOT add intros, titles, disclaimers, or commentary.\n"
        "- Do NOT remove citations ([1], [2]), References sections, or Combined Risk sections.\n"
        "- Do NOT add emoji or formatting characters not present in final_message.\n"
        "- If final_message is already clean text, copy it word-for-word.\n"
    ),
)
