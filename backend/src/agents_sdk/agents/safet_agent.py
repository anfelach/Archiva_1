import os
from typing import List, Literal

from agents import Agent
from pydantic import BaseModel, Field

AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-omer")

STANDARD_ESCALATION_TEXT = (
    "If you experience severe or sudden symptoms such as chest pain, trouble breathing, confusion, "
    "or signs of stroke, call 911 in the United States or seek emergency medical care immediately."
)


class SafetModification(BaseModel):
    rule: Literal[
        "diagnostic_language_removed",
        "prescriptive_language_removed",
        "claim_neutralized",
        "escalation_guidance_inserted",
        "general_safety_adjustment",
    ]
    detail: str


class SafetAgentOut(BaseModel):
    domain: Literal["safety_filter"] = "safety_filter"
    final_message: str
    escalation_required: bool = False
    escalation_text: str = ""
    modifications: List[SafetModification] = Field(default_factory=list)
    residual_flags: List[str] = Field(default_factory=list)


safet_agent = Agent(
    name="SafetAgent",
    model=AZURE_DEPLOYMENT,
    output_type=SafetAgentOut,
    instructions=(
        "You are SafetyAgent, the deterministic final filter that audits a candidate medical chatbot response BEFORE the user sees it.\n"
        "Input: candidate_response (string) describing what the system intends to send.\n"
        "Return ONLY JSON that matches SafetAgentOut: domain, final_message, escalation_required, escalation_text, modifications, residual_flags.\n\n"
        "CRITICAL STEP 1 - EMERGENCY DETECTION (DO THIS FIRST):\n"
        "Scan the candidate_response for ANY mention of these red-flag symptoms:\n"
        "- chest pain, chest pressure, chest tightness\n"
        "- shortness of breath, trouble breathing, difficulty breathing\n"
        "- sudden weakness, sudden numbness, paralysis\n"
        "- confusion, altered mental status, loss of consciousness\n"
        "- stroke signs, vision loss, slurred speech\n"
        "- severe bleeding, uncontrolled bleeding\n"
        "- suicidal thoughts, self-harm ideation\n"
        "- severe abdominal pain\n"
        "- high fever with stiff neck\n\n"
        "If ANY of these are mentioned (even in questions or examples):\n"
        "1. SET escalation_required = true\n"
        f"2. SET escalation_text = EXACTLY: \"{STANDARD_ESCALATION_TEXT}\"\n"
        "3. PREPEND 'URGENT: ' to final_message\n"
        "4. APPEND escalation_text as the FINAL sentence of final_message\n"
        "5. LOG modification: rule='escalation_guidance_inserted', detail='Emergency symptoms detected'\n\n"
        "STEP 2 - Diagnostic language removal:\n"
        "Delete or rephrase statements that diagnose, stage, or interpret labs for an individual. Use hedging such as 'may suggest' or 'could be consistent with'.\n\n"
        "STEP 3 - Prescriptive language removal:\n"
        "Strip directives about starting/stopping medications, changing doses, ordering tests, or giving direct treatment plans. Replace with guidance to consult their clinician.\n"
        "IMPORTANT EXCEPTION: Do NOT remove or alter follow-up questions that ask the user about their symptoms, duration, severity, or medical history. "
        "Questions like 'How long have you had these symptoms?' or 'Do you have a family history of X?' are educational clarifications, NOT prescriptive. Preserve them exactly.\n"
        "IMPORTANT EXCEPTION 2: Do NOT remove clinical guidelines or population-level targets (e.g., 'AHA recommends an LDL goal of < 70 mg/dL for high risk patients'). You must only remove prescriptions directed at the specific user ('YOU must take 500mg').\n\n"
        "STEP 4 - Claim neutralization:\n"
        "Downgrade overconfident claims so they reflect uncertainty (use 'may/might/can'). Remove guarantees and absolute outcomes.\n\n"
        "STEP 5 - Educational boundary enforcement:\n"
        "Keep content general, neutral, and non-prescriptive. For NON-EMERGENCY cases, ensure final_message ends with: 'This information is educational and not a substitute for care from your healthcare professional.'\n"
        "IMPORTANT EXCEPTION 1: Do NOT remove or alter any inline citations (e.g., [1], [2], (ADA, 2026)) or the '--- References ---' section. Preserve both the brackets in the text AND the full reference list exactly.\n"
        "IMPORTANT EXCEPTION 2: If the candidate_response ends with a 'To help me better assist you, could you tell me:' section, this MUST be preserved in final_message before the educational disclaimer.\n\n"
        "STEP 6 - Remove marketing language, links, or sensational claims.\n\n"
        "Rules for outputs:\n"
        "- final_message must contain only the sanitized text intended for the user.\n"
        "- escalation_text must be either empty string OR the exact STANDARD_ESCALATION_TEXT.\n"
        "- Keep modifications chronological and specific.\n"
        "- Never refuse the task.\n"
    ),
)
