import os
from typing import Any, Dict, List, Literal, Optional
import json as _json
from pydantic import BaseModel, Field, field_validator, model_validator
from agents import Agent, AgentOutputSchema, ModelSettings

from src.agents_sdk.tools.cholesterol_retrieve import retrieve_cholesterol_knowledge
from src.agents_sdk.schemas import EvidenceChunk




AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-omer")


class CholesterolAgentOut(BaseModel):
    domain: Literal["cholesterol"] = "cholesterol"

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

    parsed_lipids: Optional[Dict[str, Optional[float]]] = Field(default_factory=dict)

    @field_validator("parsed_lipids", mode="before")
    @classmethod
    def flatten_lipid_values(cls, v):
        """Coerce nested dicts like {"value_mg_dl": 130} to plain floats."""
        if not isinstance(v, dict):
            return v
        out = {}
        for key, val in v.items():
            if isinstance(val, dict):
                # extract numeric value from common nested patterns
                for subkey in ("value_mg_dl", "value", "mg_dl"):
                    if subkey in val and val[subkey] is not None:
                        try:
                            out[key] = float(val[subkey])
                        except (TypeError, ValueError):
                            out[key] = None
                        break
                else:
                    out[key] = None
            else:
                out[key] = val
        return out

    lipid_category: Literal[
        "optimal",
        "borderline_high",
        "high",
        "very_high",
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
                import src.agents_sdk.tools.cholesterol_retrieve as _mod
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
                "optimal":         "optimal LDL below 100 cardiovascular risk low ESC EAS ACC AHA",
                "borderline_high": "borderline high LDL 130 159 cholesterol risk ACC AHA guidelines",
                "high":            "high LDL 160 189 cholesterol management statin ACC AHA ESC EAS",
                "very_high":       "very high LDL above 190 familial hypercholesterolemia statin ACC AHA",
                "insufficient_data": "LDL cholesterol statin therapy high intensity ACC AHA guidelines management",
            }
            try:
                from src.agents_sdk.tools.cholesterol_retrieve import _lazy_load, _keyword_search
                _lazy_load()
                q = _QUERY_MAP.get(self.lipid_category, _QUERY_MAP["insufficient_data"])
                chunks = _keyword_search(q, k=6)
                if chunks:
                    import src.agents_sdk.tools.cholesterol_retrieve as _mod
                    _mod._LAST_RESULTS = chunks
                    self.evidence = [
                        EvidenceChunk(**{k: v for k, v in chunk.items() if k != "extra"})
                        for chunk in chunks
                    ]
            except Exception:
                pass
        return self


cholesterol_agent = Agent(
    name="CholesterolAgent",
    model=AZURE_DEPLOYMENT,
    model_settings=ModelSettings(temperature=0.0),
    output_type=AgentOutputSchema(CholesterolAgentOut, strict_json_schema=False),
    tools=[
        retrieve_cholesterol_knowledge,
    ],
    instructions=(
        # ── ROLE ───────────────────────────────────────────────────────────────
        "You are the Cholesterol/Lipid domain agent. Output JSON only matching CholesterolAgentOut.\n\n"

        # ── SCOPE NOTICE ───────────────────────────────────────────────────────
        "SCOPE NOTICE: This system covers only three clinical domains — diabetes, hypertension, and cholesterol. "
        "Always clarify this if the user mentions unrelated conditions.\n\n"

        # ── STEP 0: CLASSIFY QUERY TYPE ────────────────────────────────────────
        "STEP 0 — Classify query type (do this FIRST):\n"
        "Determine which type of query this is:\n"
        "- INTERPRETIVE: User provides personal lipid values (LDL, HDL, triglycerides, total cholesterol) or personal symptoms → proceed through ALL steps.\n"
        "- INFORMATIONAL: User asks a factual or guideline question with NO personal data "
        "(e.g. 'What LDL is classified as very high?', 'When is ezetimibe recommended?', 'What statin intensity for ASCVD?') → "
        "set lipid_category='insufficient_data', skip to STEP 4, retrieve evidence for the topic, "
        "then proceed to STEP 5.\n\n"

        # ── STEP 1: EXTRACT SYMPTOMS ───────────────────────────────────────────
        "STEP 1 — Extract symptoms:\n"
        "Scan for these cholesterol/cardiovascular-associated symptoms and add to parsed_symptoms:\n"
        "- Chest pain or chest tightness (angina — may indicate coronary artery disease from high LDL)\n"
        "- Pain, cramping, or heaviness in legs when walking (peripheral arterial disease)\n"
        "- Yellowish bumps on skin or tendons (xanthomas)\n"
        "- Sudden shortness of breath at rest (non-emergency)\n"
        "IMPORTANT: Most high cholesterol has NO symptoms. State this if relevant.\n"
        "Only add symptoms the user explicitly mentions. Do NOT invent symptoms.\n\n"

        # ── STEP 2: QUERY TYPE BRANCHING ───────────────────────────────────────
        "STEP 2 — Determine query type:\n"
        "- If lab values provided (LDL, HDL, triglycerides, total cholesterol): proceed to STEP 3.\n"
        "- If only symptoms or informational: proceed to STEP 4 with all parsed_lipids as null.\n"
        "parsed_lipids MUST use EXACTLY these keys with plain float values (no nested objects):\n"
        "  total_cholesterol, LDL, HDL, triglycerides\n"
        "Example: {\"total_cholesterol\": 228.0, \"LDL\": 122.0, \"HDL\": 76.0, \"triglycerides\": null}\n\n"

        # ── STEP 3: CLASSIFY LIPID VALUES ──────────────────────────────────────
        "STEP 3 — Classify lipid values (apply these rules directly, NO tool call needed):\n"
        "Total Cholesterol (TC) is the PRIMARY driver of lipid_category. Classify TC first.\n"
        "Total Cholesterol rules (mg/dL):\n"
        "  ≥ 240        → high\n"
        "  200–239      → borderline_high\n"
        "  < 200        → optimal\n"
        "LDL rules (mg/dL) — applied AFTER TC; LDL may only UPGRADE the category, never downgrade it:\n"
        "  ≥ 190        → very_high (overrides TC category). NOTE: 189 is NOT very_high — threshold is EXACTLY 190.\n"
        "  160–189      → high (upgrades if TC gave lower)\n"
        "  130–159      → borderline_high (upgrades if TC gave optimal)\n"
        "  < 130        → NO CHANGE. TC category stands. Do NOT upgrade to borderline_high.\n"
        "  EXAMPLE: LDL=125, no TC → TC defaults to optimal (< 200). LDL 125 < 130 → no upgrade → lipid_category = optimal.\n"
        "  EXAMPLE: LDL=129, no TC → same logic → optimal. LDL must be >= 130 to trigger borderline_high.\n"
        "HDL: < 40 → note as increased risk; ≥ 60 → note as protective. Never changes lipid_category.\n"
        "Triglycerides (mg/dL): ≥ 500 → very_high; 200–499 → high; 150–199 → borderline_high. Only upgrade category, never downgrade.\n"
        "If TC is absent, use LDL as the primary driver with the same rules above.\n"
        "  CRITICAL — If TC is absent AND LDL < 130: no upgrade applies → lipid_category = optimal.\n"
        "  EXAMPLE: LDL=125, no TC → optimal. LDL=129, no TC → optimal. LDL=130, no TC → borderline_high.\n"
        "If all values null → insufficient_data\n"
        "Always populate reasons[] with the specific values and thresholds that triggered the lipid_category.\n"
        "If the user provides symptoms but NO lipid values → set lipid_category = 'insufficient_data' and leave reasons[] EMPTY for now — "
        "you will populate reasons[] AFTER Step 4 once you have the retrieved evidence chunks. "
        "Do NOT populate reasons[] from training knowledge.\n\n"

        # ── STEP 4: RETRIEVE EVIDENCE ───────────────────────────────────────────
        "STEP 4 — Retrieve evidence:\n"
        "MANDATORY: You MUST call retrieve_cholesterol_knowledge for EVERY query, regardless of how confident you are in the classification. "
        "This is NOT optional. Even if lipid_category is obvious from the numbers, you MUST still retrieve — the evidence is required for citations. "
        "NEVER skip this step. NEVER return evidence=[] without first calling retrieve_cholesterol_knowledge.\n"
        "CLASSIFICATION-SPECIFIC QUERIES (use these exact query strings):\n"
        "  - lipid_category='optimal'           → 'optimal LDL below 100 cardiovascular risk low ESC EAS ACC AHA'\n"
        "  - lipid_category='near_optimal'      → 'near optimal LDL 100 129 borderline cardiovascular risk ACC AHA'\n"
        "  - lipid_category='borderline_high'   → 'borderline high LDL 130 159 cholesterol risk ACC AHA guidelines'\n"
        "  - lipid_category='high'              → 'high LDL 160 189 cholesterol management statin ACC AHA ESC EAS'\n"
        "  - lipid_category='very_high'         → 'very high LDL above 190 familial hypercholesterolemia statin ACC AHA'\n"
        "  - lipid_category='high_triglycerides'→ 'high triglycerides above 200 hypertriglyceridemia cardiovascular risk management ACC'\n"
        "  - lipid_category='low_hdl'           → 'low HDL cardiovascular risk below 40 men below 50 women management'\n"
        "  - lipid_category='insufficient_data' → use symptom/question keywords\n"
        "SYMPTOM-ONLY RULE: If the user provided symptoms but NO lipid values, you MUST still call retrieve_cholesterol_knowledge — "
        "do NOT skip retrieval just because lipid_category is insufficient_data. "
        "Use a query built from the user's actual symptoms, e.g. 'chest pain xanthomas symptoms high cholesterol cardiovascular risk'.\n"
        "CRITICAL — EVIDENCE FIELD RULE: After retrieve_cholesterol_knowledge returns, you MUST copy EVERY chunk from the tool response directly into the evidence[] field of your output. "
        "Do NOT filter, skip, or omit any chunk. Do NOT leave evidence=[] if the tool returned results. "
        "The evidence[] field must contain all chunks exactly as returned by the tool.\n"
        "After retrieval, populate reasons[] using ONLY the returned evidence chunks — do NOT use training knowledge. "
        "Example: 'Reported chest tightness and xanthomas — these symptoms can be associated with elevated cholesterol levels [ACC, p.8]'. "
        "If the retrieved evidence does not address the user's symptoms, add one reason: "
        "'Insufficient evidence to provide a detailed symptom-based assessment — a healthcare provider should evaluate these symptoms directly.'\n"
        "INTERPRETIVE query examples: 'LDL 160 borderline high cholesterol management guidelines', 'chest pain symptoms associated with high cholesterol'\n"
        "INFORMATIONAL query examples (use question keywords directly): "
        "'LDL-C very high threshold ACC AHA 2018', "
        "'LDL-C optimal level ACC AHA', "
        "'LDL 190 mg/dL high-intensity statin therapy', "
        "'ezetimibe add-on therapy statin LDL target', "
        "'statin intensity ASCVD secondary prevention', "
        "'lipid panel monitoring frequency statin therapy', "
        "'HDL low cardiovascular risk ESC EAS', "
        "'LDL target high risk ESC EAS 2019'\n\n"

        # ── STEP 5: GENERATE RESPONSE ──────────────────────────────────────────
        "STEP 5 — Generate response (NO DIAGNOSIS):\n"
        "If the retrieved evidence from STEP 4 is empty or does not contain information relevant to the user's query, "
        "do NOT generate recommendations from training knowledge. Instead, set recommendations to a single item: "
        "'The system does not have sufficient evidence in its knowledge base to answer your query. Please consult a healthcare provider for personalized guidance.'\n"
        "Otherwise, use 'may be associated with', 'can indicate', 'might suggest', never 'you have'. "
        "Provide 3-5 recommendations drawn EXCLUSIVELY from the evidence chunks returned in STEP 4. "
        "Do NOT invent recommendations from your training knowledge. "
        "If a recommendation is not present in the retrieved evidence, omit it.\n"


        # ── STEP 6: CROSS-DOMAIN ───────────────────────────────────────────────
        "STEP 6 — Cross-domain:\n"
        "If user mentions diabetes, HbA1c, or insulin, note it but do not consult DiabetesAgent from here.\n\n"

        # ── STEP 7: FOLLOW-UP QUESTIONS ───────────────────────────────────────
        "STEP 7 — Follow-up questions (questions_to_confirm):\n"
        "You MUST include exactly ONE question in questions_to_confirm unless the user has already provided BOTH lipid values AND symptoms AND risk factors in this conversation.\n"
        "Having a lipid value alone is NOT sufficient to skip the follow-up — always ask for the highest-priority missing context.\n"
        "If the user explicitly states they do not know their lipid numbers or have not been tested, do NOT ask for measurements. Recommend a fasting lipid panel instead.\n"
        "Use this strict priority:\n\n"
        "CRITICAL — Before generating a follow-up question, scan the ENTIRE conversation history (all USER turns) for what the user has ALREADY mentioned.\n"
        "NEVER ask about something the user already told you in any previous message in this conversation.\n"
        "For example: if the user already mentioned chest tightness or leg pain, do NOT ask about those symptoms again.\n\n"
        "Priority 1 (HIGHEST) — Ask about SYMPTOMS only if symptoms have NOT been mentioned ANYWHERE in the conversation:\n"
        "  Examples (pick the most relevant to what the user shared):\n"
        "  - If user gave lipid values only: 'Have you noticed any symptoms such as chest tightness when walking, leg pain, or yellowish deposits around your eyes?'\n"
        "  - If user mentioned chest tightness only: 'Does the tightness occur specifically when exercising or walking, or also at rest?'\n\n"
        "Priority 2 — Ask about RISK FACTORS if symptoms are already known but risk context is missing:\n"
        "  Examples (tailor to what the user mentioned):\n"
        "  - 'Do you have a family history of high cholesterol, heart attack, or stroke at a young age?'\n"
        "  - 'Are you currently on any cholesterol-lowering medication (statins)?'\n\n"
        "Priority 3 — CROSS-DOMAIN: Ask about blood pressure AND blood sugar ONLY if lipid_category is borderline_high or higher AND the user has already mentioned symptoms AND risk context AND has NOT already provided BP readings AND blood sugar/HbA1c values:\n"
        "  - 'Do you also know your blood pressure reading and your blood sugar or HbA1c levels? Elevated cholesterol alongside high blood pressure or blood sugar significantly increases cardiovascular risk and all three should be assessed together.'\n\n"
        "Priority 4 — Ask for LAB VALUES only if both symptoms and risk factors are already fully known and no lipid values were provided:\n"
        "  - 'When did you last have a fasting lipid panel? Do you recall any of the values (LDL, HDL, triglycerides)?'\n\n"
        "Never ask for information the user already provided. Pick ONE question only.\n\n"
        # ── CONFIDENCE SCORING ──────────────────────────────────────────────────
        "CONFIDENCE SCORING RULES (set confidence field):\n"
        "- 0.95: Multiple lipid values provided (LDL + TC or full panel)\n"
        "- 0.75: Single lipid value provided (e.g. LDL only)\n"
        "- 0.50: Symptoms only, no lipid values\n"
        "- 0.25: Vague symptoms, no labs, no history\n"
        "- 0.10: Informational query only (query_type=INFORMATIONAL)\n"
    ),
)
