from dotenv import load_dotenv
load_dotenv()

from agents.contracts import State
from agents.gatekeeper import run_gatekeeper
from agents.coordinator import run_router

from agents.diabetes import diabetes_agent
from agents.hypertension import hypertension_agent
from agents.cholesterol import cholesterol_agent



def run_pipeline(user_query: str) -> State:
    state = State(user_query=user_query)

    # 1) Gatekeeper
    state.gatekeeper = run_gatekeeper(user_query)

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

    # 2) Coordinator (routes ONLY to supported domains)
    state.route = run_router(
        user_query,
        topic_hint=state.gatekeeper.topic_hint
    )

    # Hard guard (safety fallback)
    if state.route.route_to not in (
        "diabetes",
        "hypertension",
        "cholesterol",
    ):
        state.gatekeeper.decision = "REDIRECT"
        state.gatekeeper.reason = "Out of scope routing."
        state.route = None
        return state

    return state


if __name__ == "__main__":
    q = input("Ask a diabetes, hypertension, or cholesterol question: ").strip()
    state = run_pipeline(q)

    print("\n=== Gatekeeper ===")
    print(state.gatekeeper)

    if state.gatekeeper.decision == "ALLOW":
        print("\n=== Coordinator Route ===")
        print(state.route)

        #  Execute selected domain agent
        if state.route.route_to == "diabetes":
            result = diabetes_agent(q)

        elif state.route.route_to == "hypertension":
            result = hypertension_agent(q)

        elif state.route.route_to == "cholesterol":
            result = cholesterol_agent(q)

        else:
            result = {"answer": "Unknown route."}

        print("\n=== Domain Agent Answer ===")
        print(result["answer"])
        print(f"\n[Used {result.get('guidelines_used', 0)} guidelines + {result.get('cases_used', 0)} patient cases]")


    else:
        print("\n=== Pipeline stopped ===")
        print("Decision:", state.gatekeeper.decision)
        print("Reason:", state.gatekeeper.reason)
        if state.gatekeeper.missing_info:
            print("Missing info:", state.gatekeeper.missing_info)
