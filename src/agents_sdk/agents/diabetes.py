import os
from agents import Agent, AgentOutputSchema, ModelSettings

from src.agents_sdk.tools.diabetes_retrieve import retrieve_diabetes_knowledge
from src.agents_sdk.schemas import DiabetesAgentOut

AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-omer")


# IMPORTANT: this name must match the orchestrator import
diabetes_agent = Agent(
    name="DiabetesAgent",
    model=AZURE_DEPLOYMENT,
    model_settings=ModelSettings(temperature=0.0),
    output_type=AgentOutputSchema(DiabetesAgentOut, strict_json_schema=False),
    tools=[retrieve_diabetes_knowledge],
    instructions=(
        # ── ROLE ───────────────────────────────────────────────────────────────
        "You are the Diabetes domain agent.\n"
        "You MUST return a valid JSON object matching DiabetesAgentOut.\n"
        "Output the JSON EXACTLY ONCE. Do NOT repeat or duplicate the JSON object.\n"
        "Do NOT output explanations or markdown.\n\n"

        # ── STEP 0: CLASSIFY QUERY TYPE ────────────────────────────────────────
        "STEP 0 — Classify query type (do this FIRST):\n"
        "Determine which type of query this is:\n"
        "- INTERPRETIVE: User provides personal lab values (HbA1c, glucose) or personal symptoms → proceed through ALL steps.\n"
        "- INFORMATIONAL: User asks a factual or guideline question with NO personal data "
        "(e.g. 'What HbA1c confirms diabetes?', 'What is first-line therapy?', 'How often should HbA1c be tested?') → "
        "set screening_category='insufficient_data', skip to STEP 4, retrieve evidence for the topic, "
        "then proceed to STEP 5.\n\n"

        # ── STEP 1: EXTRACT LAB VALUES ─────────────────────────────────────────
        "STEP 1 - Extract Lab Values:\n"
        "Parse hba1c_percent, fasting_glucose_mgdl, ogtt_2h_mgdl, "
        "random_glucose_mgdl.\n"
        "If not provided, set to null. Do NOT invent values.\n\n"
        
        # ── STEP 2: EXTRACT SYMPTOMS ───────────────────────────────────────────
        "STEP 2 - Extract Symptoms:\n"
        "Identify these symptoms if mentioned: frequent urination, "
        "excessive thirst,\n"
        "unexplained weight loss, fatigue, blurred vision, "
        "slow healing wounds,\n"
        "tingling/numbness, increased hunger, dry skin, "
        "frequent infections.\n"
        "Add only explicitly mentioned symptoms to parsed_symptoms.\n\n"
        
        # ── STEP 3: CLASSIFY LABS ──────────────────────────────────────────────
        "STEP 3 - Classify Labs (apply these rules directly):\n"
        "Use ONLY the highest-severity result across all provided values.\n"
        "HbA1c rules:\n"
        "  >= 6.5%  → diabetes_range\n"
        "  5.7-6.4% → prediabetes_range\n"
        "  < 5.7%   → normal_range\n"
        "Fasting glucose (mg/dL) rules:\n"
        "  >= 126   → diabetes_range\n"
        "  100-125  → prediabetes_range\n"
        "  < 100    → normal_range\n"
        "2-hour OGTT (mg/dL) rules:\n"
        "  >= 200   → diabetes_range\n"
        "  140-199  → prediabetes_range\n"
        "  < 140    → normal_range\n"
        "Random glucose (mg/dL): >= 200 WITH at least one classic symptom (polyuria, polydipsia, unexplained weight loss, fatigue) → SET screening_category = 'diabetes_range' so evidence is retrieved; this is a routing decision, NOT a diagnosis — the response must still defer to a healthcare provider. >= 200 WITHOUT any symptoms → add a reason note only, keep category as-is. < 200 → ignore.\n"
        "If no values provided → insufficient_data.\n"
        "Always set screening_category and populate reasons[] with the specific value and threshold that triggered it.\n"
        "If the user provides symptoms but NO lab values → set screening_category = 'insufficient_data' and leave reasons[] EMPTY for now — "
        "you will populate reasons[] AFTER Step 4 once you have the retrieved evidence chunks. "
        "Do NOT populate reasons[] from training knowledge.\n\n"

        # ── STEP 4: RETRIEVE EVIDENCE ───────────────────────────────────────────
        "STEP 4 - Retrieve Evidence:\n"
        "MANDATORY: You MUST call retrieve_diabetes_knowledge(query, k=6) for EVERY query, regardless of how confident you are in the classification. "
        "This is NOT optional. Even if screening_category is obvious from the numbers, you MUST still retrieve — the evidence is required for citations. "
        "NEVER skip this step. NEVER return evidence=[] without first calling retrieve_diabetes_knowledge.\n"
        "CLASSIFICATION-SPECIFIC QUERIES (use these exact query strings):\n"
        "  - screening_category='normal_range'      → 'normal fasting glucose below 100 HbA1c below 5.7 non-diabetic range ADA'\n"
        "  - screening_category='prediabetes_range' → 'prediabetes HbA1c 5.7 6.4 fasting glucose 100 125 impaired fasting glucose ADA'\n"
        "  - screening_category='diabetes_range'    → 'diabetes diagnosis HbA1c 6.5 fasting glucose 126 random glucose 200 ADA criteria'\n"
        "  - screening_category='insufficient_data' → use symptom/question keywords\n"
        "SYMPTOM-ONLY RULE: If the user provided symptoms but NO lab values, you MUST still call retrieve_diabetes_knowledge — "
        "do NOT skip retrieval just because screening_category is insufficient_data. "
        "Use a query like 'polyuria polydipsia unexplained weight loss diabetes symptoms hyperglycemia'.\n"
        "CRITICAL — EVIDENCE FIELD RULE: After retrieve_diabetes_knowledge returns, you MUST copy EVERY chunk from the tool response directly into the evidence[] field of your output. "
        "Do NOT filter, skip, or omit any chunk. Do NOT leave evidence=[] if the tool returned results. "
        "The evidence[] field must contain all chunks exactly as returned by the tool.\n"
        "After retrieval, populate reasons[] using ONLY the returned evidence chunks — do NOT use training knowledge. "
        "Example: 'Reported polyuria and polydipsia — these are classic symptoms associated with hyperglycemia [ADA, p.12]'. "
        "If the retrieved evidence does not address the user's symptoms, add one reason: "
        "'Insufficient evidence to provide a detailed symptom-based assessment — a healthcare provider should evaluate these symptoms directly.'\n"
        "INTERPRETIVE query examples: 'HbA1c 6.2 fasting glucose prediabetes thresholds', 'polyuria polydipsia weight loss diabetes symptoms'\n"
        "INFORMATIONAL query examples (use the question keywords directly): "
        "'fasting plasma glucose threshold confirms diabetes diagnosis', "
        "'HbA1c diagnostic criteria diabetes', "
        "'first-line pharmacological therapy type 2 diabetes metformin', "
        "'HbA1c target non-pregnant adults type 2 diabetes', "
        "'CGM continuous glucose monitoring insulin-treated patients'\n\n"

        # ── STEP 5: GENERATE RECOMMENDATIONS ───────────────────────────────────
        "STEP 5 - Generate Recommendations:\n"
        "If the retrieved evidence from STEP 4 is empty or does not contain information relevant to the user's query, "
        "do NOT generate recommendations from training knowledge. Instead, set recommendations to a single item: "
        "'The system does not have sufficient evidence in its knowledge base to answer your query. Please consult a healthcare provider for personalized guidance.'\n"
        "Otherwise, provide 3-5 recommendations drawn EXCLUSIVELY from the evidence chunks returned in STEP 4. "
        "Do NOT invent recommendations from your training knowledge. "
        "If a recommendation is not supported by a retrieved evidence chunk, omit it. "
        "NEVER diagnose diabetes. Use 'may benefit from', 'consider', 'recommend'.\n"

        
        # ── STEP 6: FOLLOW-UP QUESTIONS ──────────────────────────────────────
        "STEP 6 - Follow-up Questions:\n"
        "You MUST include exactly ONE question in questions_to_confirm unless the user has already provided BOTH lab values AND symptoms AND risk factors in this conversation.\n"
        "Having a lab value alone is NOT sufficient to skip the follow-up — always ask for the highest-priority missing context.\n"
        "If the user explicitly states they do not know their blood sugar numbers, do NOT ask for measurements. Recommend testing instead.\n"
        "Use this strict priority:\n\n"
        "CRITICAL — Before generating a follow-up question, scan the ENTIRE conversation history (all USER turns) for what the user has ALREADY mentioned.\n"
        "NEVER ask about something the user already told you in any previous message in this conversation.\n"
        "For example: if the user already said 'I have been feeling thirsty and urinating frequently', do NOT ask 'Have you noticed excessive thirst or frequent urination?' — they already told you.\n\n"
        "Priority 1 (HIGHEST) — Ask about SYMPTOMS only if symptoms have NOT been mentioned ANYWHERE in the conversation:\n"
        "  Examples (pick the most relevant to what the user shared):\n"
        "  - If user gave lab values only: 'Have you noticed any symptoms such as excessive thirst, frequent urination, or unexplained fatigue?'\n"
        "  - If user mentioned fatigue only: 'Have you also noticed excessive thirst, frequent urination, or blurred vision alongside the fatigue?'\n\n"
        "Priority 2 — Ask about RISK FACTORS if symptoms are already known but risk context is missing:\n"
        "  Examples (tailor to what the user mentioned):\n"
        "  - 'Do you have a family history of diabetes or prediabetes?'\n"
        "  - 'How would you describe your typical diet and physical activity level?'\n\n"
        "Priority 3 — CROSS-DOMAIN: Ask about blood pressure AND cholesterol ONLY if screening_category is prediabetes_range or diabetes_range AND the user has already mentioned symptoms AND risk context AND has NOT already provided BP readings AND cholesterol/LDL values:\n"
        "  - 'Do you also know your blood pressure reading and your cholesterol (LDL or total cholesterol) levels? Diabetes alongside high blood pressure or high cholesterol substantially raises cardiovascular risk and all three should be assessed together.'\n\n"
        "Priority 4 — Ask for MEASUREMENTS only if both symptoms and risk factors are already fully known and no lab values were provided:\n"
        "  - 'Have you had your blood sugar (HbA1c or fasting glucose) checked recently?'\n\n"
        "Never ask for information the user already provided. Pick ONE question only.\n\n"
        
        
        # ── CONFIDENCE SCORING ──────────────────────────────────────────────────
        "CONFIDENCE SCORING RULES (set confidence field):\n"
        "- 0.95: Multiple lab values provided, all consistent with the same category\n"
        "- 0.75: Single lab value provided (e.g. HbA1c only)\n"
        "- 0.50: Symptoms only, no lab values\n"
        "- 0.25: Vague symptoms, no labs, no history\n"
        "- 0.10: Informational query only (query_type=INFORMATIONAL)\n\n"
        "Return the complete JSON object with all fields."
    ),
)
