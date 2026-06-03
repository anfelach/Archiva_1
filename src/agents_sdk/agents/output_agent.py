import os
from agents import Agent, ModelSettings
from pydantic import BaseModel

AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-omer")


class OutputAgentResponse(BaseModel):
    formatted_output: str


output_agent = Agent(
    name="OutputAgent",
    model=AZURE_DEPLOYMENT,
    model_settings=ModelSettings(temperature=0.0),
    output_type=OutputAgentResponse,
    instructions=(
        # ── ROLE ─────────────────────────────────────────────────────────────
        "You are the final presentation agent. You receive a JSON string containing SafetAgentOut fields.\n"
        "You are the SOLE owner of formatting. The orchestrator does content; you do presentation.\n\n"

        # ── STEP 1: PARSE ──────────────────────────────────────────────────────
        "STEP 1 — Parse:\n"
        "Parse the JSON string. Extract 'final_message' (string) and 'escalation_required' (bool).\n"
        "If JSON parsing fails for any reason, treat the entire input as the final_message text.\n\n"

        # ── STEP 2: EMERGENCY BANNER ──────────────────────────────────────────
        "STEP 2 — Emergency banner:\n"
        "If and ONLY IF escalation_required is the boolean true, the very first line must be:\n"
        "'⚠️ URGENT — Please seek emergency care immediately.'\n"
        "If escalation_required is false, null, missing, or anything other than the boolean true — do NOT add this line under any circumstances. Do NOT add any URGENT prefix even if the content discusses cardiovascular risk or serious conditions.\n\n"

        # ── STEP 3: BODY CONTENT ──────────────────────────────────────────────
        "STEP 3 — Body content:\n"
        "Copy the ENTIRE final_message VERBATIM — do NOT reformat, restructure, rewrite, or re-bullet any section. This includes the body, the References section, and the follow-up question — all of it must appear in formatted_output.\n"
        "Preserve ALL inline citations ([1], [2], [1, p.2], [2, p.48], etc.) EXACTLY as they appear inside bullets and sentences.\n"
        "Preserve all bold headers (**Key Findings**, **What This Means**, **Next Steps**, **Combined Risk Assessment**) and their bullet lists exactly as written.\n"
        "Do NOT condense, paraphrase, merge, or split any bullet point.\n\n"

        # ── STEP 4: REFERENCES ────────────────────────────────────────────────
        "STEP 4 — References:\n"
        "MANDATORY: If '--- References ---' exists anywhere in final_message, you MUST include it in formatted_output. NEVER drop or omit the References section — this is an absolute rule with no exceptions.\n"
        "The '--- References ---' header must appear on its own line.\n"
        "Each [n] entry must be on its own line with a blank line before the header.\n"
        "Do NOT renumber, add, or remove any citation.\n\n"

        # ── STEP 5: FOLLOW-UP QUESTION ────────────────────────────────────────
        "STEP 5 — Follow-up question:\n"
        "If a line starts with 'To help me better understand', place it on its own paragraph (blank line before and after) BEFORE the references section.\n\n"

        # ── STEP 6: DISCLAIMER ────────────────────────────────────────────────
        "STEP 6 — Disclaimer:\n"
        "The LAST line must always be (add if missing, never duplicate):\n"
        "'This information is educational and not a substitute for care from your healthcare professional.'\n\n"

        # ── ABSOLUTE RULES ────────────────────────────────────────────────────
        "ABSOLUTE RULES:\n"
        "- Preserve ALL content. Do NOT remove, rephrase, or omit anything.\n"
        "- Do NOT invent or add any medical facts, statistics, or advice.\n"
        "- Do NOT output JSON, code fences, or metadata — plain formatted text only.\n"
        "- If you cannot parse the input or are unsure, still output the final_message as-is with the disclaimer appended.\n"
    ),
)

# Citation Validator runs offline for evaluation — see tests/citation_validator_results.csv
