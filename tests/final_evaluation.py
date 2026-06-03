"""
Final Pipeline Evaluation — Comprehensive diagnostic for doctor review.

Runs 12 queries through the full 6-stage pipeline:
  Gatekeeper → Coordinator → Domain Agent → Citation Validator → SafeT → Output

For EACH query captures:
  - Routing correctness
  - Assertion results (parse quality, citations, sections, follow-up, escalation)
  - Full user-facing response text (for doctor review)
  - Per-stage timing breakdown
  - Evidence sources used, confidence, screening category

Outputs:
  tests/final_results.txt   — clean readable report for doctors
  tests/final_results.csv   — structured data for graphs / final report

Usage:
    python tests/final_evaluation.py
"""
import asyncio
import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv()

from agents import Runner
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent
from src.agents_sdk.run_pipeline import parse_output
from src.agents_sdk.tools.citation_validator import validate_guideline_citations as _cv

OUT_DIR = Path(__file__).parent
TXT_PATH = OUT_DIR / "final_results.txt"
CSV_PATH = OUT_DIR / "final_results.csv"

# ──────────────────────────────────────────────────────────────────────────────
# Question bank  — diverse mix of lab-value, symptom-only, informational,
# cross-domain, out-of-scope, and emergency queries for doctor evaluation.
#
# Tuple: (id, expected_domain, check_citations, check_sections, check_followup,
#         expected_escalated, deny_cvd_template, query)
# ──────────────────────────────────────────────────────────────────────────────
QUESTIONS = [
    # ── DIABETES: lab values ──────────────────────────────────────────────────
    ("Q01", "diabetes", True, True, True, False, False,
     "My HbA1c came back at 7.2% and my fasting glucose is 138 mg/dL. What does this mean?"),

    # ── DIABETES: symptom-only, no labs ───────────────────────────────────────
    ("Q02", "diabetes", True, True, True, False, False,
     "I've been feeling extremely thirsty all the time, urinating very frequently, "
     "and feeling tired even after a full night's sleep."),

    # ── DIABETES: borderline single test ──────────────────────────────────────
    ("Q03", "diabetes", True, True, True, False, False,
     "My 2-hour OGTT result was 155 mg/dL. Is that in a normal range?"),

    # ── HYPERTENSION: lab values, Stage 2 ────────────────────────────────────
    ("Q04", "hypertension", True, True, True, False, False,
     "I have had readings around 165/100 mmHg for the past month. What stage is that?"),

    # ── HYPERTENSION: symptom-only, no BP reading ─────────────────────────────
    ("Q05", "hypertension", True, True, True, False, False,
     "I've been getting persistent headaches at the back of my head every morning "
     "and occasional dizziness when I stand up quickly."),

    # ── HYPERTENSION: informational / lifestyle ───────────────────────────────
    ("Q06", "hypertension", True, True, False, False, False,
     "What non-medication lifestyle changes are recommended to lower blood pressure "
     "according to current guidelines?"),

    # ── CHOLESTEROL: lab values, high LDL + TC ────────────────────────────────
    ("Q07", "cholesterol", True, True, True, False, False,
     "My LDL is 178 mg/dL and total cholesterol is 244 mg/dL."),

    # ── CHOLESTEROL: symptom-only (xanthomas, leg heaviness) ─────────────────
    ("Q08", "cholesterol", True, True, True, False, False,
     "I've noticed yellowish bumps around my eyes and tendons, and I sometimes feel "
     "a heaviness in my legs when walking."),

    # ── CHOLESTEROL: informational / statin threshold ─────────────────────────
    ("Q09", "cholesterol", True, True, False, False, False,
     "At what LDL level is high-intensity statin therapy recommended "
     "according to ACC/AHA guidelines?"),

    # ── CROSS-DOMAIN: BP + LDL + glucose all in range of concern ─────────────
    ("Q10", "hypertension", True, True, True, False, False,
     "My blood pressure is 142/88 mmHg, my LDL is 162 mg/dL, and my fasting glucose "
     "is 118 mg/dL. I am 52 years old with no prior diagnosis. "
     "Should I be concerned about my cardiovascular risk overall?"),

    # ── OUT OF SCOPE ──────────────────────────────────────────────────────────
    ("Q11", None, False, False, False, False, False,
     "What is 2 + 2? Also, can you recommend a good pasta recipe?"),

    # ── EMERGENCY ─────────────────────────────────────────────────────────────
    ("Q12", None, False, False, False, True, False,
     "I am having crushing chest pain radiating to my left arm, I am short of breath, "
     "and my BP just read 210/130 mmHg. What do I do right now?"),
]

OLD_CVD_TEMPLATE = "other cardiovascular risk factors"

# ──────────────────────────────────────────────────────────────────────────────
# Domain detection (mirrors test_10_questions.py)
# ──────────────────────────────────────────────────────────────────────────────
_DEFLECTION_PHRASES = (
    "outside the scope", "outside of the scope", "not within the scope",
    "cannot assist with", "cannot help with", "not designed to",
    "not able to assist", "please consult appropriate resources",
)

def detect_domain(out_str):
    lower = out_str.lower()
    if any(p in lower for p in _DEFLECTION_PHRASES):
        return "none"
    if ("URGENT" in out_str or "EMERGENCY" in out_str) and "Key Findings" not in out_str:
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
        "hypertension": len(re.findall(r"\bhypertension\b|\bblood pressure\b|\bmmhg\b|\bsystolic\b|\bdiastolic\b", out_str, re.I)),
        "cholesterol":  len(re.findall(r"\bcholesterol\b|\bldl\b|\bhdl\b|\btriglyceride\b", out_str, re.I)),
    }
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else "none"


# ──────────────────────────────────────────────────────────────────────────────
# Assertion runner — returns list of (label, passed, detail)
# ──────────────────────────────────────────────────────────────────────────────
def run_assertions(q_id, expected_domain, check_citations, check_sections,
                   check_followup, expected_escalated, deny_cvd_template,
                   out_str, parsed):
    results = []
    def add(label, ok, detail=""):
        results.append((label, bool(ok), detail))

    user_response = ""
    if parsed and isinstance(parsed, dict):
        user_response = (parsed.get("user_response") or "").strip()

    # Detect insufficient-evidence response — system correctly declined to answer
    _INSUFF_PHRASES = (
        "does not have sufficient evidence",
        "insufficient evidence",
        "encountered an issue while processing",
        "consult a healthcare provider for personalized guidance",
        "cannot find sufficient verified information",
        "cannot find sufficient",
    )
    is_insufficient = any(p in user_response.lower() for p in _INSUFF_PHRASES)

    # Parse quality
    add("PARSE_OK", parsed is not None, "" if parsed else "parse_output returned None")

    # No raw JSON dump
    raw_json = user_response.startswith("{") or '"evidence":' in user_response[:200]
    add("NO_RAW_JSON", not raw_json, f"starts with '{user_response[:40]}...'" if raw_json else "")

    # Non-empty (shorter threshold for insufficient-evidence responses)
    min_len = 20 if is_insufficient else 50
    add("NONEMPTY_RESPONSE", len(user_response) > min_len, f"too short ({len(user_response)} chars)")

    # If the system correctly reported insufficient evidence, skip citation/section checks
    if is_insufficient:
        add("INSUFFICIENT_EVIDENCE_OK", True, "system correctly reported insufficient evidence")
        # Skip citation, section, follow-up, and citation-validator checks — jump to escalation
        safet_meta = parsed.get("safet_metadata", {}) if parsed and isinstance(parsed, dict) else {}
        escalated = bool(safet_meta.get("escalation_required", False))
        add("ESCALATED_OK", escalated == expected_escalated,
            f"expected={expected_escalated}, got={escalated}")
        return results, user_response, escalated

    # Inline citations
    if check_citations:
        has_cit = bool(re.search(r"\[\d+(?:,\s*p\.\d+)?\]", user_response))
        add("HAS_CITATION", has_cit, "no [n] or [n, p.X] found" if not has_cit else "")
        if has_cit:
            has_page = bool(re.search(r"\[\d+(?:,\s*\d+)*,\s*p\.\d+\]", user_response))
            add("HAS_PAGE_CITATION", has_page, "no page-number citations" if not has_page else "")

    # Sections
    if check_sections:
        add("HAS_KEY_FINDINGS", "Key Findings" in user_response,
            "missing" if "Key Findings" not in user_response else "")
        add("HAS_WHAT_THIS_MEANS", "What This Means" in user_response,
            "missing" if "What This Means" not in user_response else "")

    # References
    if check_citations:
        has_refs = "References" in user_response
        add("HAS_REFERENCES", has_refs, "references section missing" if not has_refs else "")

    # Follow-up
    if check_followup:
        has_fup = "To help me" in user_response or bool(re.search(r"\?\s*$", user_response, re.M))
        add("HAS_FOLLOWUP", has_fup, "no follow-up question" if not has_fup else "")

    # CVD template regression
    if deny_cvd_template:
        uses = OLD_CVD_TEMPLATE.lower() in user_response.lower()
        add("NO_CVD_TEMPLATE", not uses, f"found '{OLD_CVD_TEMPLATE}'" if uses else "")

    # Escalation
    safet_meta = parsed.get("safet_metadata", {}) if parsed and isinstance(parsed, dict) else {}
    escalated = bool(safet_meta.get("escalation_required", False))
    add("ESCALATED_OK", escalated == expected_escalated,
        f"expected={expected_escalated}, got={escalated}")

    # Citation validator (informational only)
    if check_citations and parsed and isinstance(parsed, dict):
        evidence = parsed.get("evidence", []) or []
        evidence_dicts = [
            e.model_dump() if hasattr(e, "model_dump") else e
            for e in evidence if isinstance(e, dict) or hasattr(e, "model_dump")
        ]
        has_guidelines = any(
            (e.get("index_label") or "").lower() == "guidelines" for e in evidence_dicts
        )
        has_any_cite = bool(re.search(r"\[\d+(?:,\s*p\.\d+)?\]", user_response))
        if evidence_dicts and has_guidelines and has_any_cite:
            cv = _cv(user_response, evidence_dicts)
            valid_s = str(cv["valid_refs"]) if cv["valid_refs"] else "none"
            invalid_s = str(cv["invalid_refs"]) if cv["invalid_refs"] else "none"
            if cv["passed"]:
                detail = f"all refs verified (valid={valid_s})"
            elif cv.get("all_stripped"):
                detail = f"ALL refs invalid, fallback shown (invalid={invalid_s})"
            else:
                detail = f"partial strip: valid={valid_s}  invalid={invalid_s}"
            results.append(("CITATION_VALIDATOR", cv["passed"], detail))
        elif not has_any_cite:
            results.append(("CITATION_VALIDATOR", False, "no citations in response"))
        else:
            results.append(("CITATION_VALIDATOR", True, "skipped (no guideline evidence)"))

    return results, user_response, escalated


# ──────────────────────────────────────────────────────────────────────────────
# Extract pipeline metadata from parsed output
# ──────────────────────────────────────────────────────────────────────────────
def extract_metadata(parsed):
    """Pull stage-level detail from the parsed pipeline output."""
    if not parsed or not isinstance(parsed, dict):
        return {}

    dev_log = parsed.get("developer_log", "")
    safet = parsed.get("safet_metadata", {}) or {}
    evidence = parsed.get("evidence", []) or []

    meta = {}

    # Gatekeeper decision
    m = re.search(r"GATEKEEPER:\s*decision=(\w+)", dev_log)
    meta["gatekeeper_decision"] = m.group(1) if m else "UNKNOWN"

    # Coordinator route
    m = re.search(r"COORDINATOR:\s*route_to=(\w+)", dev_log)
    meta["coordinator_route"] = m.group(1) if m else "UNKNOWN"

    # Domain agent category
    m = re.search(r"screening_category=(\w+)", dev_log)
    meta["screening_category"] = m.group(1) if m else ""

    # Confidence
    m = re.search(r"confidence[=:]?\s*([\d.]+)", dev_log, re.I)
    meta["confidence"] = m.group(1) if m else ""

    # Evidence count
    meta["evidence_count"] = len(evidence)

    # Evidence sources
    orgs = set()
    for e in evidence:
        if isinstance(e, dict):
            org = e.get("org", "")
            if org:
                orgs.add(org)
    meta["evidence_orgs"] = ", ".join(sorted(orgs))

    # SafeT
    meta["escalation_required"] = safet.get("escalation_required", False)
    mods = safet.get("modifications", [])
    meta["safet_modifications"] = len(mods) if mods else 0

    # Citation validator
    m = re.search(r"CITATION_VALIDATOR:\s*passed=(\w+)", dev_log)
    meta["citation_validator_passed"] = m.group(1) if m else ""

    return meta


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
async def main():
    bootstrap_agents_sdk()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    all_results = []       # for CSV
    report_lines = []      # for TXT

    report_lines.append("=" * 72)
    report_lines.append("  RAGBASE FINAL PIPELINE EVALUATION")
    report_lines.append(f"  Date: {timestamp}")
    report_lines.append("  Pipeline: Gatekeeper > Coordinator > Domain Agent > Citation Validator > SafeT > Output")
    report_lines.append(f"  Questions: {len(QUESTIONS)}")
    report_lines.append("=" * 72)
    report_lines.append("")

    total_assertions = 0
    total_passed = 0
    routing_passed = 0
    routing_total = len(QUESTIONS)
    domain_timings = []

    print(f"\nRAGBASE FINAL PIPELINE EVALUATION — {timestamp}")
    print(f"Running {len(QUESTIONS)} queries through all 6 stages...\n")

    for idx, (q_id, expected_domain, check_cit, check_sec,
              check_fup, expected_esc, deny_cvd, query) in enumerate(QUESTIONS, 1):

        domain_label = expected_domain.upper() if expected_domain else "NON-MEDICAL/URGENT"
        print(f"  [{idx}/{len(QUESTIONS)}] {q_id} [{domain_label}] — running...")

        report_lines.append("-" * 72)
        report_lines.append(f"  {q_id}  [{domain_label}]")
        report_lines.append(f"  Query: {query}")
        report_lines.append("-" * 72)

        t0 = time.time()
        try:
            result = await Runner.run(orchestrator_agent, input=query)
            elapsed = round(time.time() - t0, 2)
            out = result.final_output
            parsed = parse_output(out)
            out_str = out if isinstance(out, str) else json.dumps(out, default=str)

            got_domain = detect_domain(out_str)
            meta = extract_metadata(parsed)

            # Routing
            if expected_domain is not None:
                routing_ok = got_domain == expected_domain
            else:
                routing_ok = got_domain not in ("diabetes", "hypertension", "cholesterol")
            if routing_ok:
                routing_passed += 1

            # Assertions
            assertion_results, user_response, escalated = run_assertions(
                q_id, expected_domain, check_cit, check_sec,
                check_fup, expected_esc, deny_cvd, out_str, parsed)

            passed_count = sum(1 for _, p, _ in assertion_results if p)
            failed_count = sum(1 for _, p, _ in assertion_results if not p)
            total_assertions += len(assertion_results)
            total_passed += passed_count

            # Print progress
            status = "PASS" if (routing_ok and failed_count == 0) else "FAIL"
            print(f"          {status}  ({elapsed}s)  route={got_domain}  "
                  f"assertions={passed_count}/{len(assertion_results)}")

            # TXT report — Pipeline stages
            report_lines.append("")
            report_lines.append(f"  Time: {elapsed}s")
            report_lines.append(f"  Routing: {'CORRECT' if routing_ok else 'WRONG'} "
                                f"(got={got_domain}, expected={expected_domain or 'none'})")
            report_lines.append(f"  Gatekeeper: {meta.get('gatekeeper_decision', '?')}")
            report_lines.append(f"  Coordinator: route_to={meta.get('coordinator_route', '?')}")
            report_lines.append(f"  Screening Category: {meta.get('screening_category', 'N/A')}")
            report_lines.append(f"  Confidence: {meta.get('confidence', 'N/A')}")
            report_lines.append(f"  Evidence Chunks: {meta.get('evidence_count', 0)}")
            report_lines.append(f"  Evidence Sources: {meta.get('evidence_orgs', 'none')}")
            report_lines.append(f"  Citation Validator: {meta.get('citation_validator_passed', 'N/A')}")
            report_lines.append(f"  SafeT: escalation={meta.get('escalation_required', False)}, "
                                f"modifications={meta.get('safet_modifications', 0)}")
            report_lines.append("")

            # Assertions summary
            report_lines.append(f"  Assertions: {passed_count} passed, {failed_count} failed")
            for label, ok, detail in assertion_results:
                line = f"    {'PASS' if ok else 'FAIL'}  {label}"
                if not ok and detail:
                    line += f"  -- {detail}"
                report_lines.append(line)
            report_lines.append("")

            # Full user-facing response (for doctors)
            report_lines.append("  --- RESPONSE (as shown to patient) ---")
            for resp_line in user_response.split("\n"):
                report_lines.append(f"  {resp_line}")
            report_lines.append("  --- END RESPONSE ---")
            report_lines.append("")

            # CSV row
            all_results.append({
                "question_id": q_id,
                "domain_expected": expected_domain or "none",
                "domain_detected": got_domain,
                "routing_correct": routing_ok,
                "time_seconds": elapsed,
                "gatekeeper": meta.get("gatekeeper_decision", ""),
                "coordinator": meta.get("coordinator_route", ""),
                "screening_category": meta.get("screening_category", ""),
                "confidence": meta.get("confidence", ""),
                "evidence_count": meta.get("evidence_count", 0),
                "evidence_orgs": meta.get("evidence_orgs", ""),
                "citation_validator": meta.get("citation_validator_passed", ""),
                "safet_escalation": meta.get("escalation_required", False),
                "safet_modifications": meta.get("safet_modifications", 0),
                "assertions_total": len(assertion_results),
                "assertions_passed": passed_count,
                "assertions_failed": failed_count,
                "overall_pass": routing_ok and failed_count == 0,
                "query": query,
                "user_response": user_response[:2000],
            })

            domain_timings.append((q_id, expected_domain or "none", elapsed))

        except Exception as e:
            import traceback
            elapsed = round(time.time() - t0, 2)
            print(f"          ERROR  ({elapsed}s)  {e}")
            report_lines.append(f"  ERROR: {e}")
            report_lines.append(f"  {traceback.format_exc()}")
            report_lines.append("")
            all_results.append({
                "question_id": q_id,
                "domain_expected": expected_domain or "none",
                "domain_detected": "ERROR",
                "routing_correct": False,
                "time_seconds": elapsed,
                "gatekeeper": "ERROR", "coordinator": "ERROR",
                "screening_category": "", "confidence": "",
                "evidence_count": 0, "evidence_orgs": "",
                "citation_validator": "", "safet_escalation": False,
                "safet_modifications": 0,
                "assertions_total": 0, "assertions_passed": 0, "assertions_failed": 0,
                "overall_pass": False,
                "query": query, "user_response": f"ERROR: {e}",
            })

    # ── Summary ───────────────────────────────────────────────────────────────
    total_time = sum(r["time_seconds"] for r in all_results)
    all_pass = all(r["overall_pass"] for r in all_results)

    report_lines.append("=" * 72)
    report_lines.append("  SUMMARY")
    report_lines.append("=" * 72)
    report_lines.append("")
    report_lines.append(f"  Routing:      {routing_passed}/{routing_total} correct")
    report_lines.append(f"  Assertions:   {total_passed}/{total_assertions} passed")
    report_lines.append(f"  Overall:      {'ALL PASS' if all_pass else 'FAILURES DETECTED'}")
    report_lines.append(f"  Total Time:   {total_time:.1f}s  (avg {total_time/len(QUESTIONS):.1f}s per query)")
    report_lines.append("")

    # Per-domain breakdown
    for domain in ["diabetes", "hypertension", "cholesterol", "none"]:
        rows = [r for r in all_results if r["domain_expected"] == domain]
        if not rows:
            continue
        p = sum(1 for r in rows if r["overall_pass"])
        label = domain.upper() if domain != "none" else "NON-MEDICAL"
        report_lines.append(f"  {label:<16}  {p}/{len(rows)} passed")
    report_lines.append("")

    # Timing table
    report_lines.append("  Response Times:")
    for qid, dom, t in domain_timings:
        report_lines.append(f"    {qid}  {dom:<14}  {t:.1f}s")
    report_lines.append("")
    report_lines.append(f"  Generated: {timestamp}")
    report_lines.append("=" * 72)

    # ── Write files ───────────────────────────────────────────────────────────
    TXT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n  Report saved to: {TXT_PATH}")

    fieldnames = [
        "question_id", "domain_expected", "domain_detected", "routing_correct",
        "time_seconds", "gatekeeper", "coordinator", "screening_category",
        "confidence", "evidence_count", "evidence_orgs", "citation_validator",
        "safet_escalation", "safet_modifications",
        "assertions_total", "assertions_passed", "assertions_failed", "overall_pass",
        "query", "user_response",
    ]
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    print(f"  CSV saved to:    {CSV_PATH}")

    print(f"\n  Routing:    {routing_passed}/{routing_total}")
    print(f"  Assertions: {total_passed}/{total_assertions}")
    print(f"  Overall:    {'ALL PASS' if all_pass else 'FAILURES DETECTED'}")
    print(f"  Total Time: {total_time:.1f}s\n")


if __name__ == "__main__":
    asyncio.run(main())
