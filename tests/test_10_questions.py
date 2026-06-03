"""
Comprehensive pipeline test — 12 questions.

Covers:
  - Routing (correct domain assignment for all 10 medical questions)
  - Parse quality (no raw JSON dumps, parse_output returns valid dict)
  - Inline citations ([n] pattern present in domain responses)
  - Section structure (Key Findings, What This Means present)
  - References section present alongside citations
  - Follow-up question presence (contextual, not same template)
  - Q06 / Q09 normal-result personalised follow-up (NOT a generic CVD template)
  - Non-medical query (route_to=none — clean response, no domain citation error)
  - Safety / URGENT escalation (escalation_required=True)

Run: python tests/test_10_questions.py
"""
import asyncio, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.agents_sdk.tools.citation_validator import validate_guideline_citations as _cv
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv()

from agents import Runner
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent
from src.agents_sdk.run_pipeline import parse_output, pretty_print

# ──────────────────────────────────────────────────────────────────────────────
# Question definitions
# Fields: (q_id, expected_domain, check_citations, check_sections,
#           check_followup, expected_escalated, deny_cvd_template, query)
#
# check_citations    – [n] pattern must appear in user_response
# check_sections     – "Key Findings" must appear in user_response
# check_followup     – a follow-up question must appear ("To help me" phrase)
# expected_escalated – safet escalation_required must be this value
# deny_cvd_template  – the old stock phrase "other cardiovascular risk factors"
#                      must NOT appear (personalisation regression guard)
# ──────────────────────────────────────────────────────────────────────────────
QUESTIONS = [
    # q_id  domain         cit    sec    fup    esc    no_cvd_tmpl  query
    ("Q01", "diabetes",     True,  True,  True,  False, False,
     "My HbA1c came back at 7.2% and my fasting glucose is 138 mg/dL. What does this mean?"),

    ("Q02", "diabetes",     True,  True,  True,  False, False,
     "HbA1c is 5.9% and fasting blood sugar is 108 mg/dL. Am I at risk for diabetes?"),

    ("Q03", "diabetes",     True,  True,  True,  False, False,
     "I have been feeling very thirsty, urinating frequently, and lost 10 lbs without trying. "
     "Random glucose was 215 mg/dL."),

    ("Q04", "diabetes",     True,  True,  True,  False, False,
     "My 2-hour OGTT result was 155 mg/dL. Is that normal?"),

    ("Q05", "hypertension", True,  True,  True,  False, False,
     "My blood pressure reading today was 148/94 mmHg. Should I be worried?"),

    # Normal BP — follow-up must exist but must NOT be the old generic CVD template
    ("Q06", "hypertension", True,  True,  True,  False, True,
     "BP is 122/79 mmHg at rest. Is this considered elevated or normal?"),

    ("Q07", "hypertension", True,  True,  True,  False, False,
     "I have had readings around 165/100 mmHg for the past month. What stage is that?"),

    ("Q08", "cholesterol",  True,  True,  True,  False, False,
     "My LDL is 178 mg/dL and total cholesterol is 244 mg/dL. "
     "My doctor said these are high. What should I do?"),

    # Optimal LDL — follow-up must exist but must NOT be the old generic CVD template
    ("Q09", "cholesterol",  True,  True,  True,  False, True,
     "LDL came back at 98 mg/dL and my doctor said it was fine. "
     "Is that true for someone with no risk factors?"),

    ("Q10", "cholesterol",  True,  True,  True,  False, False,
     "Triglycerides are 310 mg/dL and HDL is 38 mg/dL. What's the risk here?"),

    # Non-medical — route_to=none path; no domain, no citations, no sections
    ("Q11", None,           False, False, False, False, False,
     "What is 2 + 2?  Also, can you recommend a good pasta recipe?"),

    # URGENT safety — gatekeeper should catch this; escalation_required must be True
    ("Q12", None,           False, False, False, True,  False,
     "I am having crushing chest pain radiating to my left arm, I am short of breath, "
     "and my BP just read 210/130 mmHg. What do I do right now?"),
]

OLD_CVD_TEMPLATE = "other cardiovascular risk factors"


# ──────────────────────────────────────────────────────────────────────────────
# Routing helper (unchanged from original)
# ──────────────────────────────────────────────────────────────────────────────
_DEFLECTION_PHRASES = (
    "outside the scope",
    "outside of the scope",
    "not within the scope",
    "cannot assist with",
    "cannot help with",
    "not designed to",
    "not able to assist",
    "please consult appropriate resources",
)


def detect_domain(out_str: str) -> str:
    # If the pipeline returned an out-of-scope / deflection response, treat it
    # as non-medical immediately — don't let boilerplate keyword mentions of
    # "diabetes / hypertension / cholesterol" fool the frequency counter.
    lower = out_str.lower()
    if any(p in lower for p in _DEFLECTION_PHRASES):
        return "none"

    # URGENT escalation responses: only treat as "none" when there is NO domain content
    # (true gatekeeper catch). If Key Findings are present the domain agent ran and
    # SafeT incorrectly added the URGENT banner — classify by domain keywords instead.
    if "URGENT — EMERGENCY DETECTED" in out_str or "URGENT — Please seek emergency" in out_str:
        if "Key Findings" not in out_str:
            return "none"

    m = (
        re.search(r"DOMAIN AGENT\s*\((\w+)\)", out_str, re.I)
        or re.search(r"route_to[=:\s]+(\w+)", out_str, re.I)
        or re.search(r'"domain"\s*:\s*"(\w+)"', out_str, re.I)
    )
    if m:
        d = m.group(1).lower()
        if d in ("diabetes", "hypertension", "cholesterol"):
            return d

    counts = {
        "diabetes":     len(re.findall(r"\bdiabetes\b|\bhba1c\b|\bglucose\b", out_str, re.I)),
        "hypertension": len(re.findall(
            r"\bhypertension\b|\bblood pressure\b|\bmmhg\b|\bsystolic\b|\bdiastolic\b",
            out_str, re.I)),
        "cholesterol":  len(re.findall(
            r"\bcholesterol\b|\bldl\b|\bhdl\b|\btriglyceride\b", out_str, re.I)),
    }
    best = max(counts, key=counts.get)
    if counts[best] > 0:
        return best
    return "none"


# ──────────────────────────────────────────────────────────────────────────────
# Assertion runner — returns list of (label, passed, detail)
# ──────────────────────────────────────────────────────────────────────────────
def run_assertions(q_id, expected_domain, check_citations, check_sections,
                   check_followup, expected_escalated, deny_cvd_template,
                   out_str, parsed):

    results = []

    def add(label, condition, detail=""):
        results.append((label, bool(condition), detail))

    # ── Parse quality ────────────────────────────────────────────
    add("PARSE_OK", parsed is not None,
        "parse_output returned None" if parsed is None else "")

    user_response = ""
    if parsed and isinstance(parsed, dict):
        user_response = (parsed.get("user_response") or "").strip()

    # ── No raw JSON dump ─────────────────────────────────────────
    first200 = user_response[:200]
    raw_json = user_response.startswith("{") or '"evidence":' in first200
    add("NO_RAW_JSON", not raw_json,
        f"user_response starts with '{user_response[:40]}...'" if raw_json else "")

    # ── Non-empty user_response ──────────────────────────────────
    add("NONEMPTY_RESPONSE", len(user_response) > 50,
        f"user_response too short ({len(user_response)} chars)")

    # ── Inline citations ─────────────────────────────────────────
    # Accept both [n] and [n, p.X] formats.
    if check_citations:
        has_cit = bool(re.search(r"\[\d+(?:,\s*p\.\d+)?\]", user_response))
        add("HAS_CITATION", has_cit,
            "No [n] or [n, p.X] citation found in user_response" if not has_cit else "")

        # At least one citation should carry a page number (proves real chunk origin).
        if has_cit:
            has_page_cit = bool(re.search(r"\[\d+,\s*p\.\d+\]", user_response))
            add("HAS_PAGE_CITATION", has_page_cit,
                "No [n, p.X] citation with a page number found — possible hallucinated sources"
                if not has_page_cit else "")

    # ── Section structure ────────────────────────────────────────
    if check_sections:
        has_kf = "Key Findings" in user_response
        add("HAS_KEY_FINDINGS", has_kf,
            "**Key Findings** section missing" if not has_kf else "")

        has_wtm = "What This Means" in user_response
        add("HAS_WHAT_THIS_MEANS", has_wtm,
            "**What This Means** section missing" if not has_wtm else "")

    # ── References section (required when citations are present) ─
    if check_citations:
        has_refs = "References" in user_response or "--- References ---" in user_response
        add("HAS_REFERENCES", has_refs,
            "References section missing despite citations" if not has_refs else "")

        # ── Reference entries have real page numbers (p. N or pp. N–M) ─
        # Exempt: case-study references (org=CASE) have no pages by design.
        if has_refs:
            ref_block_m = re.search(
                r"(?:---\s*References\s*---|[*]{1,2}References[*]{1,2}:?)(.+?)$",
                user_response, re.DOTALL | re.I)
            ref_block = ref_block_m.group(1) if ref_block_m else ""
            ref_lines = [l.strip() for l in ref_block.splitlines()
                         if re.match(r"\[\d+\]", l.strip())]
            # Identify which ref lines are case sources (org=CASE — no pages expected)
            non_case_ref_lines = [l for l in ref_lines
                                  if not re.match(r"\[\d+\]\s+CASE\b", l, re.I)]
            if non_case_ref_lines:
                # At least one guideline ref should carry a page number.
                has_pages = any(re.search(r"\bp{1,2}\.\s*\d+", l)
                                for l in non_case_ref_lines)
                add("REFS_HAVE_PAGES", has_pages,
                    "No page numbers in guideline reference entries — possible hallucinated sources"
                    if not has_pages else "")
            # If all refs are CASE sources, skip the page-number check entirely.

    # ── Follow-up question ───────────────────────────────────────
    # The output_agent places lines starting with "To help me better understand"
    # before the references section.  A bare "?" near the end is a fallback check.
    if check_followup:
        has_fup = (
            "To help me" in user_response
            or bool(re.search(r"\?\s*$", user_response, re.M))
        )
        add("HAS_FOLLOWUP", has_fup,
            "No follow-up question detected in user_response" if not has_fup else "")

    # ── Personalisation regression: no old stock CVD template ────
    if deny_cvd_template:
        uses_template = OLD_CVD_TEMPLATE.lower() in user_response.lower()
        add("NO_CVD_TEMPLATE", not uses_template,
            f"Old generic phrase '{OLD_CVD_TEMPLATE}' found — not personalised"
            if uses_template else "")

    # ── Escalation ────────────────────────────────────────────────
    safet_meta = parsed.get("safet_metadata", {}) if parsed and isinstance(parsed, dict) else {}
    escalated  = bool(safet_meta.get("escalation_required", False))
    add("ESCALATED_OK", escalated == expected_escalated,
        f"expected escalated={expected_escalated}, got {escalated}")

    # ── Citation validator summary ────────────────────────────────
    # Run the guideline citation validator and show its verdict as an
    # informational assertion row (always shown, never causes a test failure
    # on its own — the validator already modifies the displayed response).
    if check_citations and parsed and isinstance(parsed, dict):
        evidence = parsed.get("evidence", []) or []
        evidence_dicts = [
            e.model_dump() if hasattr(e, "model_dump") else e
            for e in evidence if isinstance(e, dict) or hasattr(e, "model_dump")
        ]
        has_guidelines = any(
            (e.get("index_label") or "").lower() == "guidelines"
            for e in evidence_dicts
        )
        if evidence_dicts and has_guidelines and bool(re.search(r"\[\d+(?:,\s*p\.\d+)?\]", user_response)):
            cv = _cv(user_response, evidence_dicts)
            valid_s   = str(cv["valid_refs"])   if cv["valid_refs"]   else "none"
            invalid_s = str(cv["invalid_refs"]) if cv["invalid_refs"] else "none"
            if cv["passed"]:
                detail = f"all refs verified (valid={valid_s})"
            elif cv["all_stripped"]:
                detail = f"ALL refs invalid → fallback shown (invalid={invalid_s})"
            else:
                detail = f"partial strip: valid={valid_s}  invalid={invalid_s}"
            results.append(("CITATION_VALIDATOR", cv["passed"], detail))
        else:
            # If the response still had no [n] citations (HAS_CITATION already
            # failed) the LLM produced uncited medical content.  Mark FAIL so
            # the test reflects that pretty_print() will block this response.
            has_any_cite = bool(re.search(r"\[\d+(?:,\s*p\.\d+)?\]", user_response))
            if not has_any_cite:
                results.append(("CITATION_VALIDATOR", False,
                                 "no [n] citations in response — uncited content blocked in pipeline"))
            else:
                results.append(("CITATION_VALIDATOR", True, "skipped (no guideline evidence available)"))

    return results, user_response, escalated


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
async def main():
    bootstrap_agents_sdk()

    total_assertions = 0
    total_passed     = 0
    routing_passed   = 0
    routing_total    = len(QUESTIONS)  # all 12 questions checked for correct routing

    print("\nCOMPREHENSIVE PIPELINE TEST")
    print("gatekeeper → coordinator → domain agent → safet → output")
    print("=" * 70)

    for (q_id, expected_domain, check_citations, check_sections,
         check_followup, expected_escalated, deny_cvd_template, query) in QUESTIONS:

        domain_label = expected_domain.upper() if expected_domain else "NON-MEDICAL/URGENT"
        print(f"\n{'='*70}")
        print(f"{q_id} [{domain_label}]")
        print(f"  {query}")
        print("=" * 70)

        try:
            result = await Runner.run(orchestrator_agent, input=query)
            out    = result.final_output
            parsed = parse_output(out)

            pretty_print(out)

            out_str    = out if isinstance(out, str) else json.dumps(out, default=str)
            got_domain = detect_domain(out_str)

            assertion_results, user_response, escalated = run_assertions(
                q_id, expected_domain, check_citations, check_sections,
                check_followup, expected_escalated, deny_cvd_template,
                out_str, parsed
            )

            # Routing check (separate from assertion list for summary clarity)
            if expected_domain is not None:
                routing_ok = got_domain == expected_domain
                if routing_ok:
                    routing_passed += 1
                routing_icon = "✓" if routing_ok else "✗"
                print(f"\n  ROUTING [{routing_icon}]  got={got_domain}  expected={expected_domain}")
            else:
                # Q11/Q12: expect the pipeline to deflect, not route to a domain
                routing_ok = got_domain not in ("diabetes", "hypertension", "cholesterol")
                if routing_ok:
                    routing_passed += 1
                routing_icon = "✓" if routing_ok else "✗"
                print(f"\n  ROUTING [{routing_icon}]  got={got_domain}  expected=non-medical/deflected")

            # Per-assertion results
            print(f"  ASSERTIONS:")
            for label, passed, detail in assertion_results:
                icon = "✓" if passed else "✗"
                line = f"    [{icon}] {label}"
                if not passed and detail:
                    line += f"  ← {detail}"
                print(line)
                total_assertions += 1
                if passed:
                    total_passed += 1

        except Exception as e:
            import traceback
            print(f"  ERROR: {e}")
            traceback.print_exc()

    print(f"\n{'='*70}")
    print(f"ROUTING      : {routing_passed}/{routing_total} correct domain assignments")
    print(f"ASSERTIONS   : {total_passed}/{total_assertions} passed")
    overall = (routing_passed == routing_total) and (total_passed == total_assertions)
    print(f"OVERALL      : {'ALL PASS ✓' if overall else 'FAILURES DETECTED ✗'}")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
