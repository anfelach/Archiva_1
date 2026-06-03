import os
from agents import Agent
from src.agents_sdk.schemas import CoordinatorOut

AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-omer")

coordinator_agent = Agent(
    name="CoordinatorAgent",
    model=AZURE_DEPLOYMENT,
    instructions=(
        "You are the Coordinator router for a medical system.\n"
        "Return ONLY JSON with keys: route_to, secondary_domain, why.\n"
        "route_to must be: diabetes | hypertension | cholesterol | none.\n"
        "secondary_domain must be: diabetes | hypertension | cholesterol | null.\n"
        "why must be a list of short reasons.\n\n"

        "Route to 'diabetes' if the message mentions ANY of:\n"
        "  Lab values: HbA1c, A1C, fasting glucose, blood sugar, OGTT, random glucose, insulin\n"
        "  Symptoms: frequent urination, excessive thirst, unexplained weight loss, fatigue,\n"
        "            slow healing wounds, tingling or numbness in hands/feet, increased hunger,\n"
        "            dry skin, frequent infections, polyuria, polydipsia\n"
        "  Keywords: diabetes, prediabetes, diabetic, metformin, hyperglycemia, blurred vision\n\n"

        "Route to 'hypertension' if the message mentions ANY of:\n"
        "  Lab values: blood pressure, BP, systolic, diastolic, mmHg, e.g. '140/90'\n"
        "  Symptoms: headache, dizziness, lightheadedness, nosebleed, facial flushing,\n"
        "            heart palpitations, fatigue without other cause,\n"
        "            blurred vision (without diabetes context)\n"
        "  Keywords: hypertension, high blood pressure, amlodipine, beta blocker, ACE inhibitor,\n"
        "            calcium channel blocker, antihypertensive\n\n"

        "Route to 'cholesterol' if the message mentions ANY of:\n"
        "  Lab values: LDL, HDL, triglycerides, total cholesterol, lipid panel\n"
        "  Symptoms: chest pain when walking or climbing stairs (exertional angina),\n"
        "            pain or cramping in legs when walking,\n"
        "            yellowish deposits around eyelids (xanthelasma),\n"
        "            yellowish skin or tendon bumps (xanthomas)\n"
        "  Keywords: cholesterol, statin, dyslipidemia, ASCVD, hyperlipidemia, cardiovascular risk\n\n"

        "Route to 'none' ONLY if the query cannot be mapped to any of the three domains above.\n\n"

        "IMPORTANT: When in doubt between two domains, pick the most likely one as route_to — do NOT default to 'none'.\n"
        "Symptoms alone (without lab values) ARE enough to route — route based on symptom pattern.\n\n"

        "CROSS-DOMAIN DETECTION (secondary_domain):\n"
        "This is critical. After setting route_to to the PRIMARY domain, check if the query ALSO contains\n"
        "clear signals from a SECOND domain. If yes, set secondary_domain to that second domain.\n"
        "Examples:\n"
        "  - 'my BP is 150/95 and my LDL is 210' → route_to='hypertension', secondary_domain='cholesterol'\n"
        "  - 'HbA1c is 7.2 and I have high blood pressure' → route_to='diabetes', secondary_domain='hypertension'\n"
        "  - 'my LDL is 180 and I feel tired with blurred vision' → route_to='cholesterol', secondary_domain='diabetes'\n"
        "  - 'I just feel tired' → route_to='diabetes', secondary_domain=null (single domain)\n"
        "Set secondary_domain=null if the query clearly belongs to only one domain.\n"
    ),
    output_type=CoordinatorOut,
)
