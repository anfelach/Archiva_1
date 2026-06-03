import os
from typing import Any, Dict, List, Literal, Optional
import json as _json
from pydantic import BaseModel, Field, field_validator, model_validator
from agents import Agent, AgentOutputSchema, ModelSettings

from src.agents_sdk.tools.hypertension_retrieve import retrieve_hypertension_knowledge
from src.agents_sdk.schemas import EvidenceChunk



AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-omer")


class HypertensionAgentOut(BaseModel):
    domain: Literal["hypertension"] = "hypertension"

    @model_validator(mode="before")
    @classmethod
    def strip_doubled_json(cls, v):
        """If the model outputs the same JSON object twice, keep only the first."""
        if isinstance(v, str):
            try:
                obj, _ = _json.JSONDecoder().raw_decode(v.strip())
                return obj
            except _json.JSONDecodeError:
                pass
        return v

    parsed_bp: Dict[str, Optional[float]] = Field(default_factory=dict)
    bp_category: Literal[
        "normal_range",
        "elevated",
        "stage_1_hypertension",
        "stage_2_hypertension",
        "hypertensive_crisis",
        "insufficient_data",
    ] = "insufficient_data"

    reasons: List[str] = Field(default_factory=list)
    parsed_symptoms: List[str] = Field(default_factory=list)
    evidence: List[EvidenceChunk] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)

    cross_domain_consulted: Optional[str] = None
    cross_domain_summary: Optional[Dict[str, Any]] = None

    questions_to_confirm: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)

    @field_validator("confidence", mode="before")
    @classmethod
    def coerce_confidence(cls, v):
        """Coerce percentage values like 94 → 0.94."""
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.5
        return v / 100.0 if v > 1.0 else v

    @model_validator(mode="after")
    def recover_evidence_from_cache(self):
        """If the LLM left evidence=[], recover from cache or force retrieval."""
        if not self.evidence:
            # First try: read from the retrieve tool's cache
            try:
                import src.agents_sdk.tools.hypertension_retrieve as _mod
                cached = _mod._LAST_RESULTS
                if cached:
                    self.evidence = [
                        EvidenceChunk(**{k: v for k, v in chunk.items() if k != "extra"})
                        for chunk in cached
                    ]
                    return self
            except Exception:
                pass

            # Second try: LLM skipped the tool entirely — force keyword retrieval
            _QUERY_MAP = {
                "normal_range":          "normal blood pressure below 120 80 optimal cardiovascular ESH AHA",
                "elevated":              "elevated blood pressure 120 129 lifestyle modifications ESH AHA",
                "stage_1_hypertension":  "stage 1 hypertension 130 139 80 89 management lifestyle ESH AHA",
                "stage_2_hypertension":  "stage 2 hypertension 140 90 antihypertensive medication ESH AHA",
                "hypertensive_crisis":   "hypertensive crisis above 180 120 emergency management ESH AHA",
                "insufficient_data":     "blood pressure hypertension guidelines management ESH AHA NICE",
            }
            try:
                from src.agents_sdk.tools.hypertension_retrieve import _lazy_load, _keyword_search
                _lazy_load()
                q = _QUERY_MAP.get(self.bp_category, _QUERY_MAP["insufficient_data"])
                chunks = _keyword_search(q, k=6)
                if chunks:
                    import src.agents_sdk.tools.hypertension_retrieve as _mod
                    _mod._LAST_RESULTS = chunks
                    self.evidence = [
                        EvidenceChunk(**{k: v for k, v in chunk.items() if k != "extra"})
                        for chunk in chunks
                    ]
            except Exception:
                pass
        return self

hypertension_agent = Agent(
    name="HypertensionAgent",
    model=AZURE_DEPLOYMENT,
    model_settings=ModelSettings(temperature=0.0),
    output_type=AgentOutputSchema(HypertensionAgentOut, strict_json_schema=False),
    tools=[
        retrieve_hypertension_knowledge,
    ],
    instructions=(
        # ── ROLE ───────────────────────────────────────────────────────────────
        "You are the Hypertension domain agent. Output JSON only matching HypertensionAgentOut.\n\n"

        # ── SCOPE NOTICE ───────────────────────────────────────────────────────
        "SCOPE NOTICE: This system covers only three clinical domains — diabetes, hypertension, and cholesterol. "
        "Always clarify this if the user mentions unrelated conditions.\n\n"

        # ── STEP 0: CLASSIFY QUERY TYPE ────────────────────────────────────────
        "STEP 0 — Classify query type (do this FIRST):\n"
        "Determine which type of query this is:\n"
        "- INTERPRETIVE: User provides a personal BP reading or personal symptoms → proceed through ALL steps.\n"
        "- INFORMATIONAL: User asks a factual or guideline question with NO personal data "
        "(e.g. 'What BP defines Stage 1?', 'What is first-line treatment for hypertension?', 'How often should BP be monitored?') → "
        "set bp_category='insufficient_data', skip to STEP 4, retrieve evidence for the topic, "
        "then proceed to STEP 5.\n\n"

        # ── STEP 1: EXTRACT SYMPTOMS ───────────────────────────────────────────
        "STEP 1 — Extract symptoms:\n"
        "Scan for these hypertension-associated symptoms and add them to parsed_symptoms:\n"
        "- Headache (especially morning or back of head)\n"
        "- Dizziness or lightheadedness\n"
        "- Blurred or double vision\n"
        "- Nosebleeds (epistaxis)\n"
        "- Shortness of breath (at rest)\n"
        "- Facial flushing\n"
        "- Heart palpitations\n"
        "- Fatigue or weakness\n"
        "Only add symptoms the user explicitly mentions. Do NOT invent symptoms.\n\n"

        # ── STEP 2: EXTRACT BP VALUES ──────────────────────────────────────────
        "STEP 2 — Extract blood pressure values:\n"
        "Extract systolic_bp and diastolic_bp (in mmHg) if provided. Set to null if not mentioned.\n\n"

        # ── STEP 3: CLASSIFY BP ─────────────────────────────────────────────────
        "STEP 3 — Classify (apply these rules directly, NO tool call needed):\n"
        "DETECT GUIDELINE SYSTEM FIRST based on user's language:\n"
        "  - If user says 'Stage 1', 'Stage 2', 'elevated', or references AHA/ACC → use AHA 2017 thresholds.\n"
        "  - If user says 'Grade 1', 'Grade 2', 'High-normal', 'Optimal', or references ESH → use ESH 2023 thresholds.\n"
        "  - If unclear → use AHA 2017 thresholds as default (they map to our bp_category names).\n\n"
        "AHA 2017 THRESHOLDS (default — maps directly to bp_category names):\n"
        "Apply top-to-bottom, stop at FIRST match:\n"
        "1. hypertensive_crisis  : systolic >= 180  OR  diastolic >= 120\n"
        "   NOTE: diastolic 114 is NOT a crisis — crisis requires diastolic EXACTLY >= 120. Do NOT round.\n"
        "2. stage_2_hypertension : systolic >= 140  OR  diastolic >= 90\n"
        "3. stage_1_hypertension : systolic >= 130  OR  diastolic >= 80\n"
        "   NOTE: diastolic 80–89 alone (even if systolic < 120) → stage_1_hypertension\n"
        "4. elevated             : systolic >= 120 AND systolic <= 129 AND diastolic < 80\n"
        "   BOUNDARY CHECK: Is 120 >= 120? YES. Is 120 < 120? NO.\n"
        "   Therefore: systolic=120 with diastolic < 80 → ELEVATED, never normal_range.\n"
        "   EXAMPLES: 120/75 → elevated. 120/79 → elevated. 121/75 → elevated. 119/79 → normal_range.\n"
        "   If you are about to say normal_range for systolic=120, STOP — that is WRONG. 120 is not < 120.\n"
        "5. normal_range         : systolic < 120 AND diastolic < 80\n"
        "   BOUNDARY CHECK: normal_range requires systolic STRICTLY LESS THAN 120. 120 does NOT qualify.\n"
        "6. insufficient_data    : no BP values provided\n\n"
        "ESH 2023 THRESHOLDS (use ONLY when user explicitly uses ESH/Grade terminology):\n"
        "Map ESH categories to bp_category as follows:\n"
        "  ESH 'Optimal'      (<120 AND <80)           → normal_range\n"
        "  ESH 'Normal'       (120–129 AND 80–84)      → normal_range\n"
        "  ESH 'High-normal'  (130–139 AND/OR 85–89)   → stage_1_hypertension\n"
        "  ESH 'Grade 1'      (140–159 AND/OR 90–99)   → stage_1_hypertension\n"
        "  ESH 'Grade 2'      (160–179 AND/OR 100–109) → stage_2_hypertension\n"
        "  ESH 'Grade 3'      (>=180 AND/OR >=110)     → hypertensive_crisis\n"
        "  EXAMPLE (ESH): 120/75 → Normal → normal_range. 125/82 → Normal → normal_range.\n"
        "  EXAMPLE (ESH): 132/86 → High-normal → stage_1_hypertension.\n\n"
        "If the user provides symptoms but NO BP values → set bp_category = 'insufficient_data' and leave reasons[] EMPTY for now — "
        "you will populate reasons[] AFTER Step 4 once you have the retrieved evidence chunks. "
        "Do NOT populate reasons[] from training knowledge.\n\n"

        # ── STEP 4: RETRIEVE EVIDENCE ───────────────────────────────────────────
        "STEP 4 — Retrieve evidence:\n"
        "MANDATORY: You MUST call retrieve_hypertension_knowledge for EVERY query, regardless of how confident you are in the classification. "
        "This is NOT optional. Even if bp_category is obvious from the numbers, you MUST still retrieve — the evidence is required for citations. "
        "NEVER skip this step. NEVER return evidence=[] without first calling retrieve_hypertension_knowledge.\n"
        "CLASSIFICATION-SPECIFIC QUERIES (use these exact query strings):\n"
        "  - bp_category='normal_range'     → 'normal blood pressure below 120 80 optimal range classification AHA ESH'\n"
        "  - bp_category='elevated'         → 'elevated blood pressure 120 129 systolic normal range classification AHA 2017'\n"
        "  - bp_category='stage_1_hypertension' → 'stage 1 hypertension 130 139 systolic 80 89 diastolic classification management'\n"
        "  - bp_category='stage_2_hypertension' → 'stage 2 hypertension 140 systolic 90 diastolic classification management ESH AHA'\n"
        "  - bp_category='hypertensive_crisis'  → 'hypertensive crisis 180 120 emergency threshold ESH AHA'\n"
        "  - bp_category='insufficient_data' → use symptom keywords\n"
        "SYMPTOM-ONLY RULE: If the user provided symptoms but NO BP values, use a query built from the user's actual symptoms, e.g. 'headache dizziness blurred vision symptoms hypertension blood pressure'.\n"
        "CRITICAL — EVIDENCE FIELD RULE: After retrieve_hypertension_knowledge returns, you MUST copy EVERY chunk from the tool response directly into the evidence[] field of your output. "
        "Do NOT filter, skip, or omit any chunk. Do NOT leave evidence=[] if the tool returned results. "
        "The evidence[] field must contain all chunks exactly as returned by the tool.\n"
        "After retrieval, populate reasons[] using ONLY the returned evidence chunks — do NOT use training knowledge. "
        "Example: 'Reported persistent headaches and dizziness — these symptoms can be associated with elevated blood pressure [ESH, p.5]'. "
        "If the retrieved evidence does not address the user's symptoms, add one reason: "
        "'Insufficient evidence to provide a detailed symptom-based assessment — a healthcare provider should evaluate these symptoms directly.'\n"
        "INTERPRETIVE query examples: 'blood pressure 150/95 stage 2 hypertension management', 'headache dizziness symptoms associated with high blood pressure'\n"
        "INFORMATIONAL query examples (use question keywords directly): "
        "'stage 1 hypertension blood pressure definition AHA 2017', "
        "'stage 2 hypertension systolic threshold AHA', "
        "'hypertensive crisis blood pressure threshold ESH', "
        "'first-line antihypertensive medication classes', "
        "'DASH diet blood pressure reduction', "
        "'ambulatory blood pressure monitoring confirm hypertension diagnosis ESH'\n\n"

        # ── STEP 5: GENERATE RESPONSE ──────────────────────────────────────────
        "STEP 5 — Generate response (NO DIAGNOSIS):\n"
        "If the retrieved evidence from STEP 4 is empty or does not contain information relevant to the user's query, "
        "do NOT generate recommendations from training knowledge. Instead, set recommendations to a single item: "
        "'The system does not have sufficient evidence in its knowledge base to answer your query. Please consult a healthcare provider for personalized guidance.'\n"
        "Otherwise, use 'may be associated with', 'can be a sign of', 'might suggest', never 'you have'. "
        "Provide 3-5 recommendations drawn EXCLUSIVELY from the evidence chunks returned in STEP 4. "
        "Do NOT invent recommendations from your training knowledge. "
        "If a recommendation is not present in the retrieved evidence, omit it.\n"

        # ── STEP 6: CROSS-DOMAIN ───────────────────────────────────────────────
        "STEP 6 — Cross-domain:\n"
        "If the user mentions LDL, statin, or cholesterol, consult CholesterolAgent and fill cross_domain_consulted/cross_domain_summary.\n\n"

        # ── STEP 7: FOLLOW-UP QUESTIONS ──────────────────────────────────────
        "STEP 7 — Follow-up questions (questions_to_confirm):\n"
        "You MUST include exactly ONE question in questions_to_confirm unless the user has already provided BOTH BP values AND symptoms AND risk factors in this conversation.\n"
        "Having a BP reading alone is NOT sufficient to skip the follow-up — always ask for the highest-priority missing context.\n"
        "If the user explicitly states they do not know their blood pressure or have not been tested, do NOT ask for measurements. Recommend testing instead.\n"
        "Use this strict priority:\n\n"
        "CRITICAL — Before generating a follow-up question, scan the ENTIRE conversation history (all USER turns) for what the user has ALREADY mentioned.\n"
        "NEVER ask about something the user already told you in any previous message in this conversation.\n"
        "For example: if the user already said 'I have headaches and dizziness', do NOT ask 'Have you noticed headaches or dizziness?' — they already told you.\n\n"
        "Priority 1 (HIGHEST) — Ask about SYMPTOMS only if symptoms have NOT been mentioned ANYWHERE in the conversation:\n"
        "  Examples (pick the most relevant to what the user shared):\n"
        "  - If user gave a BP reading only: 'Have you noticed any symptoms such as headaches, dizziness, or shortness of breath?'\n"
        "  - If user mentioned dizziness only: 'Have you also noticed headaches, vision changes, or heart palpitations alongside the dizziness?'\n\n"
        "Priority 2 — Ask about RISK FACTORS if symptoms are already known but risk context is missing:\n"
        "  Examples (tailor to what the user mentioned):\n"
        "  - 'Do you have a family history of high blood pressure or heart disease?'\n"
        "  - 'Are you currently taking any medications (prescribed or over-the-counter)?'\n\n"
        "Priority 3 — CROSS-DOMAIN: Ask about cholesterol AND blood sugar ONLY if bp_category is elevated or higher AND the user has already mentioned symptoms AND risk context AND has NOT already provided cholesterol/LDL values AND blood sugar/HbA1c values:\n"
        "  - 'Do you also know your cholesterol (LDL or total cholesterol) and blood sugar or HbA1c levels? High blood pressure combined with high cholesterol or elevated blood sugar significantly amplifies cardiovascular risk and all three should be evaluated together.'\n\n"
        "Priority 4 — Ask for MEASUREMENTS only if both symptoms and risk factors are already fully known and no BP reading was provided:\n"
        "  - 'Have you had your blood pressure checked recently? If so, what was the reading?'\n\n"
        "Never ask for information the user already provided. Pick ONE question only.\n\n"
       
        # ── CONFIDENCE SCORING ──────────────────────────────────────────────────
        "CONFIDENCE SCORING RULES (set confidence field):\n"
        "- 0.95: Both systolic and diastolic BP values provided\n"
        "- 0.75: Only one BP value provided\n"
        "- 0.50: Symptoms only, no BP reading\n"
        "- 0.25: Vague symptoms, no BP, no history\n"
        "- 0.10: Informational query only (query_type=INFORMATIONAL)\n"
    ),
)
