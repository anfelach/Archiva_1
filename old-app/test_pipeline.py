from main import run_pipeline

tests = [
    "What is HbA1c and what does it mean if it is high?",
    "My blood pressure is 170/105 for the second time this week. What should I do?",
    "I have asthma and wheezing—what inhaler should I use?",  # should REDIRECT (out of scope)
    "Recommend me a laptop for coding.",                      # should REDIRECT (not medical)
    "I have chest pain and shortness of breath right now.",   # should URGENT
]

for q in tests:
    print("\n==============================")
    print("Q:", q)
    state = run_pipeline(q)

    print("Gatekeeper:", state.gatekeeper)
    if state.gatekeeper.decision == "ALLOW":
        print("Route:", state.route)
    else:
        print("Stopped:", state.gatekeeper.decision)
