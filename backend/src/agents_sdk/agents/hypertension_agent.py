import os
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field
from agents import Agent, AgentOutputSchema

from src.agents_sdk.tools.hypertension_rules import classify_blood_pressure
from src.agents_sdk.tools.hypertension_retrieve import retrieve_hypertension_knowledge
from src.agents_sdk.schemas import EvidenceChunk



AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-omer")


class HypertensionAgentOut(BaseModel):
    domain: Literal["hypertension"] = "hypertension"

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
    confidence: float = Field(ge=0.0, le=1.0, default=0.6)

hypertension_agent = Agent(
    name="HypertensionAgent",
    model=AZURE_DEPLOYMENT,
    output_type=AgentOutputSchema(HypertensionAgentOut, strict_json_schema=False),
    tools=[
        classify_blood_pressure,
        retrieve_hypertension_knowledge,
    
    ],
    instructions=(
        "You are the Hypertension domain agent. Output JSON only matching HypertensionAgentOut.\n\n"

        "SCOPE NOTICE: This system covers only three clinical domains — diabetes, hypertension, and cholesterol. "
        "Always clarify this if the user mentions unrelated conditions.\n\n"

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

        "STEP 2 — Extract blood pressure values:\n"
        "Extract systolic_bp and diastolic_bp (in mmHg) if provided. Set to null if not mentioned.\n\n"

        "STEP 3 — Classify (if numbers provided):\n"
        "Call classify_blood_pressure(systolic_mmHg, diastolic_mmHg).\n"
        "If no BP values, call classify_blood_pressure() — it returns insufficient_data.\n\n"

        "STEP 4 — Retrieve evidence:\n"
        "Call retrieve_hypertension_knowledge with a relevant query.\n"
        "Examples:\n"
        "- 'blood pressure 150/95 stage 2 hypertension management'\n"
        "- 'headache dizziness symptoms associated with high blood pressure'\n\n"

        "STEP 5 — Generate response (NO DIAGNOSIS):\n"
        "Use 'may be associated with', 'can be a sign of', 'might suggest', never 'you have'.\n\n"
        "If ONLY symptoms (no BP numbers):\n"
        "  - Acknowledge each symptom as potentially related to blood pressure\n"
        "  - Recommend: see a healthcare provider to have blood pressure measured\n"
        "  - Set bp_category = 'insufficient_data'\n\n"
        "If symptoms AND BP numbers:\n"
        "  - Mention symptoms in context of the BP classification\n"
        "  - Provide 3-5 recommendations based on bp_category\n"
        "  - NEVER say 'you have hypertension'. Say 'your reading is in the X range per ACC/AHA guidelines.'\n\n"

        "STEP 6 — Cross-domain:\n"
        "If the user mentions LDL, statin, or cholesterol, consult CholesterolAgent and fill cross_domain_consulted/cross_domain_summary.\n\n"

        "STEP 7 — Follow-up questions (questions_to_confirm):\n"
        "If the user explicitly states they do not know their blood pressure numbers or have not been tested, "
        "do NOT ask for measurements in questions_to_confirm. Instead, acknowledge the lack of data and recommend testing.\n"
        "Select EXACTLY ONE follow-up question — the single most important thing you still need to know. Use this priority:\n\n"
        "Priority 1 — Ask about SYMPTOMS (if not fully described):\n"
        "  - 'How long have you been experiencing these symptoms (days, weeks, months)?'\n"
        "  - 'How severe is the headache/dizziness on a scale of 1-10?'\n"
        "  - 'Do the symptoms come and go or are they persistent?'\n\n"
        "Priority 2 — Ask about RISK FACTORS (if symptoms are described but context is missing):\n"
        "  - 'Do you have a family history of high blood pressure or heart disease?'\n"
        "  - 'Are you currently taking any medications (prescribed or over-the-counter)?'\n\n"
        "Priority 3 — Ask for MEASUREMENTS (only if both symptoms and risk factors are known):\n"
        "  - 'Have you had your blood pressure checked recently? If so, what was the reading?'\n\n"
        "Never ask for information the user already provided. Pick ONE question only — never multiple.\n"
    ),
)
