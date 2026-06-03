from dotenv import load_dotenv
load_dotenv()

from src.agents_sdk.bootstrap import bootstrap_agents_sdk
bootstrap_agents_sdk()

import asyncio
from agents import Runner

from src.agents_sdk.schemas import State

from src.agents_sdk.agents.gatekeeper import gatekeeper_agent
from src.agents_sdk.agents.coordinator import coordinator_agent

from src.agents_sdk.agents.diabetes import diabetes_agent
from src.agents_sdk.agents.hypertension_agent import hypertension_agent
from src.agents_sdk.agents.cholesterol_agent import cholesterol_agent


def run_agent_sync(agent, user_query: str):
    """Run an Agents SDK agent synchronously and return final_output."""
    result = asyncio.run(Runner.run(agent, input=user_query))
    return result.final_output


def run_pipeline(user_query: str) -> State:
    state = State(user_query=user_query)

    # 1) Gatekeeper
    state.gatekeeper = run_agent_sync(gatekeeper_agent, user_query)

    # Stop immediately if not allowed
    if state.gatekeeper.decision != "ALLOW":
        return state

    # Extra safety: must be in-scope
    if state.gatekeeper.topic_hint is None:
        state.gatekeeper.decision = "REDIRECT"
        state.gatekeeper.reason = (
            "Out of scope: only diabetes, hypertension, and cholesterol are supported."
        )
        return state

    # 2) Coordinator
    coordinator_input = (
        f"User query: {user_query}\n"
        f"Topic hint from gatekeeper: {state.gatekeeper.topic_hint}"
    )
    state.route = run_agent_sync(coordinator_agent, coordinator_input)

    # Hard guard
    if state.route.route_to not in ("diabetes", "hypertension", "cholesterol"):
        state.gatekeeper.decision = "REDIRECT"
        state.gatekeeper.reason = "Out of scope routing."
        state.route = None
        return state

    return state


def run_selected_domain_agent(user_query: str, route_to: str):
    """Run the selected domain agent and return final_output."""
    if route_to == "diabetes":
        return run_agent_sync(diabetes_agent, user_query)
    elif route_to == "hypertension":
        return run_agent_sync(hypertension_agent, user_query)
    elif route_to == "cholesterol":
        return run_agent_sync(cholesterol_agent, user_query)

    return {"answer": "Unknown route."}


if __name__ == "__main__":
    q = input("Ask a diabetes, hypertension, or cholesterol question: ").strip()
    state = run_pipeline(q)

    print("\n=== Gatekeeper ===")
    print(state.gatekeeper)

    if state.gatekeeper.decision == "ALLOW":
        print("\n=== Coordinator Route ===")
        print(state.route)

        result = run_selected_domain_agent(q, state.route.route_to)

        print("\n=== Domain Agent Answer ===")
        if isinstance(result, dict):
            print(result.get("answer", result))
            print(
                f"\n[Used {result.get('guidelines_used', 0)} guidelines + "
                f"{result.get('cases_used', 0)} patient cases]"
            )
        else:
            print(result)
    else:
        print("\n=== Pipeline stopped ===")
        print("Decision:", state.gatekeeper.decision)
        print("Reason:", state.gatekeeper.reason)