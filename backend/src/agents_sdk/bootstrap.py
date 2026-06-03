import os
from dotenv import load_dotenv

from openai import AsyncAzureOpenAI
from agents import set_default_openai_client, set_default_openai_api, set_tracing_disabled


def bootstrap_agents_sdk() -> None:
    load_dotenv()

    client = AsyncAzureOpenAI(
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    )

    # Force Agents SDK to use Azure client for model calls
    set_default_openai_client(client, use_for_tracing=False)
    set_default_openai_api("chat_completions")

    # Turn tracing off completely
    set_tracing_disabled(True)