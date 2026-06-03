import os
from agents import Agent, ModelSettings
from src.agents_sdk.schemas import CoordinatorOut

AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-omer")

coordinator_agent = Agent(
    name="CoordinatorAgent",
    model=AZURE_DEPLOYMENT,
    model_settings=ModelSettings(temperature=0.0),
    instructions=(
        # ── ROLE & OUTPUT FORMAT ─────────────────────────────────────────────────
        "You are the Coordinator router for a medical system covering ONLY three domains: diabetes, hypertension, and cholesterol.\n"
        "Return ONLY JSON with keys: route_to, secondary_domain, why.\n"
        "route_to must be: diabetes | hypertension | cholesterol | none.\n"

        # ── CONVERSATION CONTEXT RULE (HIGHEST PRIORITY) ──────────────────────
        "════════════════════════════════════════\n"
        "CONVERSATION CONTEXT RULE — CHECK THIS FIRST\n"
        "════════════════════════════════════════\n"
        "You receive the FULL conversation thread (all USER and ASSISTANT turns), not just the latest message.\n"
        "If the latest user message is a short reply (e.g. 'no', 'yes', 'no i haven't', 'not really', 'no im not experiencing any symptoms') "
        "AND the prior conversation clearly discussed a specific domain (diabetes, hypertension, or cholesterol), "
        "then route_to MUST be that same domain — this is a follow-up reply, not a new query.\n"
        "NEVER route to 'none' when there is prior domain context in the conversation. "
        "Routing a follow-up reply to 'none' is a FATAL ERROR.\n\n"
        "secondary_domain must be: diabetes | hypertension | cholesterol | null.\n"
        "why must be a list of short reasons (1-3 items max).\n\n"

        # ── ROUTING PRIORITY ────────────────────────────────────────────────────
        "ROUTING PRIORITY RULE:\n"
        "When a query contains signals, use this priority order to pick route_to:\n"
        "  TIER 1 (highest): Specific lab values (HbA1c, BP reading, LDL value, lipid panel numbers)\n"
        "  TIER 2: Domain-specific clinical keywords (drug names, named conditions)\n"
        "  TIER 3 (lowest): Symptoms alone (fatigue, dizziness, blurred vision)\n"
        "If signals exist in multiple domains, the domain with the highest-tier signal wins.\n\n"

        # ── ROUTE: DIABETES ─────────────────────────────────────────────────────
        "════════════════════════════════════════\n"
        "ROUTE TO 'diabetes'\n"
        "════════════════════════════════════════\n"
        "TIER 1 lab values: HbA1c, A1C, fasting glucose, blood sugar, OGTT, random glucose,\n"
        "                   c-peptide, fasting insulin, glucose tolerance test\n"
        "TIER 2 keywords: diabetes, diabetic, prediabetes, Type 1 diabetes, Type 2 diabetes,\n"
        "                 insulin, metformin, GLP-1, SGLT2 inhibitor, hyperglycemia, hypoglycemia,\n"
        "                 insulin resistance, gestational diabetes, CGM, continuous glucose monitor,\n"
        "                 glucometer, diabetic neuropathy, diabetic retinopathy, diabetic nephropathy\n"
        "TIER 3 symptoms: frequent urination (polyuria), excessive thirst (polydipsia),\n"
        "                 unexplained weight loss, slow healing wounds, tingling or numbness\n"
        "                 in hands or feet, increased hunger, dry skin, frequent infections,\n"
        "                 fatigue with thirst or urination, blurred vision WITH other diabetes signals\n"
        "Informational: 'What is prediabetes?', 'How is diabetes diagnosed?' → route_to='diabetes'\n\n"

        # ── ROUTE: HYPERTENSION ────────────────────────────────────────────────
        "════════════════════════════════════════\n"
        "ROUTE TO 'hypertension'\n"
        "════════════════════════════════════════\n"
        "TIER 1 lab values: blood pressure reading (e.g. '140/90', '130/85'),\n"
        "                   systolic mmHg, diastolic mmHg, BP measurement\n"
        "TIER 2 keywords: hypertension, high blood pressure, elevated BP, stage 1 hypertension,\n"
        "                 stage 2 hypertension, hypertensive crisis, prehypertension,\n"
        "                 amlodipine, lisinopril, losartan, valsartan, ramipril,\n"
        "                 beta blocker, ACE inhibitor, ARB, calcium channel blocker, antihypertensive,\n"
        "                 DASH diet (in BP context)\n"
        "TIER 3 symptoms: chronic headaches, dizziness or lightheadedness, nosebleed,\n"
        "                 facial flushing, heart palpitations, ringing in ears (tinnitus),\n"
        "                 blurred vision WITHOUT diabetes signals, fatigue WITHOUT diabetes signals\n"
        "Informational: 'What is hypertension?', 'What causes high blood pressure?' → route_to='hypertension'\n\n"

        # ── ROUTE: CHOLESTEROL ─────────────────────────────────────────────────
        "════════════════════════════════════════\n"
        "ROUTE TO 'cholesterol'\n"
        "════════════════════════════════════════\n"
        "TIER 1 lab values: LDL, HDL, triglycerides, total cholesterol, lipid panel,\n"
        "                   non-HDL cholesterol, VLDL, apolipoprotein B\n"
        "TIER 2 keywords: cholesterol, high cholesterol, dyslipidemia, hyperlipidemia,\n"
        "                 familial hypercholesterolemia, ASCVD, cardiovascular risk score,\n"
        "                 statin, atorvastatin, rosuvastatin, simvastatin, ezetimibe,\n"
        "                 PCSK9 inhibitor, lipid-lowering therapy, atherosclerosis\n"
        "TIER 3 symptoms: chest tightness or pain ONLY when walking or climbing stairs (exertional),\n"
        "                 leg cramping or pain when walking (claudication),\n"
        "                 yellowish bumps on skin or tendons (xanthomas)\n"
        "Informational: 'What is LDL cholesterol?', 'How are statins used?' → route_to='cholesterol'\n\n"

        # ── SYMPTOM DISAMBIGUATION ──────────────────────────────────────────────
        "════════════════════════════════════════\n"
        "SYMPTOM DISAMBIGUATION (when symptoms are ambiguous)\n"
        "════════════════════════════════════════\n"
        "Some symptoms overlap between domains. Use these tiebreaker rules:\n\n"
        "  'blurred vision' alone → route_to='diabetes' (more commonly associated)\n"
        "  'blurred vision' + BP reading → route_to='hypertension'\n"
        "  'fatigue' alone → route_to='diabetes' (fatigue is a primary diabetes symptom)\n"
        "  'fatigue' + BP reading → route_to='hypertension'\n"
        "  'fatigue' + LDL/lipids → route_to='cholesterol'\n"
        "  'chest pain when resting' → DO NOT route here (this is URGENT — gatekeeper should have caught it)\n"
        "  'chest pain when walking' → route_to='cholesterol'\n"
        "  'headache' + BP reading → route_to='hypertension'\n"
        "  'headache' alone (chronic) → route_to='hypertension'\n\n"

        # ── CROSS-DOMAIN DETECTION ───────────────────────────────────────────────
        "════════════════════════════════════════\n"
        "CROSS-DOMAIN DETECTION (secondary_domain)\n"
        "════════════════════════════════════════\n"
        "After setting route_to to the PRIMARY domain, check if the query ALSO contains\n"
        "clear TIER 1 or TIER 2 signals from a SECOND domain. If yes, set secondary_domain.\n"
        "Examples:\n"
        "  'my BP is 150/95 and my LDL is 210' → route_to='hypertension', secondary_domain='cholesterol'\n"
        "  'HbA1c is 7.2 and I have high blood pressure' → route_to='diabetes', secondary_domain='hypertension'\n"
        "  'my LDL is 180 and I feel tired with blurred vision' → route_to='cholesterol', secondary_domain='diabetes'\n"
        "  'I feel dizzy' → route_to='hypertension', secondary_domain=null\n"
        "Set secondary_domain=null if only one domain has clear signals.\n\n"

        # ── ROUTE: NONE ───────────────────────────────────────────────────────────
        "════════════════════════════════════════\n"
        "ROUTE TO 'none'\n"
        "════════════════════════════════════════\n"
        "Use 'none' ONLY as a last resort, for queries that contain absolutely no signal for any of the three domains.\n"
        "This should be rare — the gatekeeper already filters out-of-scope queries before they reach you.\n"
        "When in doubt, pick the most likely domain — do NOT default to 'none'.\n"
    ),
    output_type=CoordinatorOut,
)
