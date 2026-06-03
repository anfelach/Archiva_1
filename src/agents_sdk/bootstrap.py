import os
from dotenv import load_dotenv

from openai import AsyncAzureOpenAI
from agents import set_default_openai_client, set_default_openai_api, set_tracing_disabled

def bootstrap_agents_sdk() -> None:
    load_dotenv()
    set_tracing_disabled(True)
    set_default_openai_api("chat_completions")

    client = AsyncAzureOpenAI(
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    )
    set_default_openai_client(client)
