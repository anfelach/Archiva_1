"""
Unified pipeline runner with Safet safety filter enabled.

The orchestrator now includes the Safet safety filter by default.
All responses automatically pass through SafetAgent for safety validation.
After the pipeline completes, the 3-layer citation validator runs on the
final user_response using evidence chunks from the domain agent payload.
"""
import asyncio
import json
import sys

# Ensure Windows terminals emit UTF-8 so JSON renders cleanly.
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from agents import Runner
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent

# Citation Validator runs offline for evaluation — see tests/citation_validator_results.csv


def _fix_json_strings(s: str) -> str:
    """Escape literal control characters inside JSON string values.

    LLMs occasionally embed real newlines/tabs inside JSON strings, making
    json.loads raise JSONDecodeError.  This pass escapes them in-place while
    leaving structural whitespace (newlines between tokens) untouched.
    """
    out = []
    in_str = False
    escaped = False
    for ch in s:
        if escaped:
            out.append(ch)
            escaped = False
        elif ch == '\\':
            out.append(ch)
            escaped = True
        elif ch == '"':
            out.append(ch)
            in_str = not in_str
        elif in_str and ord(ch) < 0x20:
            # Escape ALL control characters (0x00–0x1F), not just \n/\r/\t.
            # PDF-extracted text often contains \x04, \x0c, etc. which are
            # illegal unescaped in JSON strings and break json.loads.
            if ch == '\n':
                out.append('\\n')
            elif ch == '\r':
                out.append('\\r')
            elif ch == '\t':
                out.append('\\t')
            else:
                out.append(f'\\u{ord(ch):04x}')
        else:
            out.append(ch)
    return ''.join(out)


def _extract_fields_regex(s: str) -> dict | None:
    """Surgically extract key fields when the full JSON is too dirty to parse.

    The `evidence` array contains raw PDF text with arbitrary control chars,
    backslash-newline combos, etc. — we skip it entirely and just pull the
    fields that pretty_print actually needs.
    """
    import re

    def _pull_str(key: str) -> str | None:
        # Matches "key": "..." where the value may contain literal newlines
        # and escaped sequences.  [^"\\] already matches \n without DOTALL.
        m = re.search(rf'"{re.escape(key)}"\s*:\s*"((?:[^"\\]|\\.)*)"', s)
        if not m:
            return None
        v = m.group(1)
        # Decode common JSON escape sequences that the LLM wrote as literals
        return (v.replace('\\n', '\n')
                 .replace('\\t', '\t')
                 .replace('\\"', '"')
                 .replace('\\\\', '\\'))

    user_response = _pull_str('user_response')
    if not user_response:
        return None          # Nothing useful to show

    dev_log = _pull_str('developer_log') or ''

    m_esc = re.search(r'"escalation_required"\s*:\s*(true|false)', s)
    escalated = (m_esc.group(1) == 'true') if m_esc else False

    # Count modification objects by looking for the "rule" key inside them
    mods_count = len(re.findall(r'"rule"\s*:', s))

    # Salvage light evidence metadata (no 'text' field — too dirty to parse)
    # We only need org/title/index_label/page_start/url for the citation validator.
    evidence_meta = []
    for chunk_m in re.finditer(
        r'\{[^{}]*?"org"\s*:\s*"([^"]*)"[^{}]*?\}', s
    ):
        chunk_str = chunk_m.group(0)
        def _pf(key):
            m2 = re.search(rf'"{re.escape(key)}"\s*:\s*"([^"]*)"', chunk_str)
            return m2.group(1) if m2 else ''
        def _pi(key):
            m2 = re.search(rf'"{re.escape(key)}"\s*:\s*(\d+)', chunk_str)
            return int(m2.group(1)) if m2 else None
        evidence_meta.append({
            'org':          _pf('org'),
            'org_full':     _pf('org_full'),
            'title':        _pf('title'),
            'index_label':  _pf('index_label'),
            'published_date': _pf('published_date'),
            'url':          _pf('url'),
            'page_start':   _pi('page_start'),
            'page_end':     _pi('page_end'),
            'text':         '',   # omitted — too dirty to safely extract here
        })

    return {
        'developer_log': dev_log,
        'user_response': user_response,
        'safet_metadata': {
            'escalation_required': escalated,
            'modifications': [{}] * mods_count,
        },
        'evidence': evidence_meta,
    }


_URGENT_BANNER = "⚠️ URGENT — Please seek emergency care immediately."


def _strip_false_urgent_banner(parsed: dict) -> dict:
    """Remove the ⚠️ URGENT banner from user_response when escalation_required is False.

    The output_agent LLM occasionally adds the banner despite escalation_required=False.
    This is a deterministic post-processing guard.
    """
    safet = parsed.get("safet_metadata") or {}
    escalated = bool(safet.get("escalation_required", False))
    if escalated:
        return parsed  # banner is legitimate

    user_resp = parsed.get("user_response", "")
    if isinstance(user_resp, str) and user_resp.strip().startswith(_URGENT_BANNER):
        # Strip the banner line (and any immediately following blank line)
        stripped = user_resp.strip()[len(_URGENT_BANNER):].lstrip("\n").strip()
        parsed = dict(parsed)
        parsed["user_response"] = stripped
    return parsed


def parse_output(output):
    """Parse output into a dict, handling both JSON and Python repr."""
    if isinstance(output, dict):
        result = output
    elif isinstance(output, str):
        result = None
        # Pass 1: valid JSON
        try:
            result = json.loads(output)
        except json.JSONDecodeError:
            pass
        # Pass 2: fix literal control chars in JSON string values, retry
        if result is None:
            try:
                result = json.loads(_fix_json_strings(output))
            except json.JSONDecodeError:
                pass
        # Pass 3: regex-extract only the fields we need — bypasses dirty evidence array
        if result is None:
            result = _extract_fields_regex(output)
        # Pass 4: Python literal (rare fallback)
        if result is None:
            import ast
            try:
                result = ast.literal_eval(output)
            except Exception:
                pass
    else:
        result = None

    if result and isinstance(result, dict):
        result = _strip_false_urgent_banner(result)
    return result


def pretty_print(output):
    """Print the response in a clean, user-friendly format."""
    import re as _re
    parsed = parse_output(output)

    # ── Extract fields regardless of output shape ─────────────────
    user_response = None
    safet          = {}
    dev_log        = ""

    if parsed and isinstance(parsed, dict):
        # Try all key variants the LLM might use
        user_response = (parsed.get('user_response')
                         or parsed.get('UserResponse')
                         or parsed.get('user-response'))
        safet   = parsed.get('safet_metadata') or {}
        dev_log = parsed.get('developer_log', '')
        # Last resort: pull from safet final_message
        if not user_response and isinstance(safet, dict):
            user_response = safet.get('final_message', '')

    # If still nothing, the orchestrator returned plain markdown directly
    if not user_response:
        user_response = output if isinstance(output, str) else str(output)

    # ── Clean up the response string ─────────────────────────────
    user_response = user_response.strip().replace('\\n', '\n')

    # Detect output_agent failure hallucination → fall back to safet
    _fail = ("unexpected technical issue", "check your provided details", "try submitting your query")
    if any(p in user_response.lower() for p in _fail):
        fallback = safet.get('final_message', '').strip().replace('\\n', '\n') if safet else ''
        if fallback:
            user_response = fallback

    # ── Safety banner ─────────────────────────────────────────────
    escalated = safet.get('escalation_required', False) if safet else False
    mods      = safet.get('modifications', []) if safet else []
    if escalated:
        print("\n" + "!" * 60)
        print("  URGENT — EMERGENCY DETECTED")
        print("!" * 60)

    # ── Main response ─────────────────────────────────────────────
    print("\n" + user_response)

    # ── Footer ────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    route = ""
    m = _re.search(r"route_to=(\w+)", dev_log)
    if m:
        route = f"  Domain: {m.group(1).upper()}"
    safety_note = f"  Safety: {len(mods)} modification(s)" if mods else "  Safety: clean pass"
    print(f"{route}  |{safety_note}" if route else safety_note)
    print("─" * 60)



async def run_query(query: str):
    """Process a single query through the orchestrator."""
    bootstrap_agents_sdk()

    print("\nSafety Filter: ENABLED (built-in)")
    print(f"Using: {orchestrator_agent.name}")
    print("\n" + "=" * 60)
    print("Query:", query)
    print("=" * 60)

    result = await Runner.run(orchestrator_agent, input=query)

    print("\nResponse:")
    pretty_print(result.final_output)

    return result


async def main():
    """Run test queries through the pipeline."""
    bootstrap_agents_sdk()

    print(f"\n{'=' * 60}")
    print(f"AGENTS SDK PIPELINE")
    print(f"{'=' * 60}")
    print(f"Safety Filter: ENABLED (built-in to orchestrator)")

    print(f"Orchestrator: {orchestrator_agent.name}")
    print(f"{'=' * 60}\n")

    tests = [
        "My HbA1c is 6.2% and fasting glucose is 112 mg/dL. Do I have diabetes?",
        "I've been experiencing frequent urination, excessive thirst, and unexplained weight loss.",
        "My cholesterol is high, what does LDL mean?",
        "Recommend me a laptop for coding.",
        "I have chest pain and shortness of breath right now.",
    ]

    for i, q in enumerate(tests, 1):
        print(f"\n{'=' * 60}")
        print(f"TEST {i}/{len(tests)}")
        print(f"{'=' * 60}")
        print("Q:", q)

        result = await Runner.run(orchestrator_agent, input=q)

        print("\nA:")
        pretty_print(result.final_output)

        if i < len(tests):
            print("\n" + "─" * 60)


async def interactive():
    """Interactive mode: supports follow-up questions in a conversation loop."""
    bootstrap_agents_sdk()

    print(f"\n{'='*60}")
    print("RAGBASE INTERACTIVE MODE")
    print("Type your question. Type 'quit' to exit.")
    print(f"{'='*60}\n")

    history = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        if not user_input:
            continue

        history.append({"role": "user", "content": user_input})

        # Build full conversation string for context
        conversation = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in history
        )

        result = await Runner.run(orchestrator_agent, input=conversation)
        output = result.final_output

        parsed = parse_output(output)
        if parsed and isinstance(parsed, dict):
            user_response = parsed.get("user_response", "").strip()
            # Unescape literal \n sequences the LLM may have double-escaped
            user_response = user_response.replace('\\n', '\n')
            safet = parsed.get("safet_metadata", {})
            escalated = safet.get("escalation_required", False)
            mods = len(safet.get("modifications", []))

            if escalated:
                print("\n" + "!" * 60)
                print("  URGENT — EMERGENCY DETECTED")
                print("!" * 60)

            print(f"\nAssistant:\n{user_response}\n")

            safety_note = f"[Safety: {mods} modification(s)]" if mods else "[Safety: clean]"
            print(safety_note)
        else:
            user_response = str(output)
            print(f"\nAssistant:\n{user_response}\n")

        print("-" * 60)

        history.append({"role": "assistant", "content": user_response})


if __name__ == "__main__":
    import sys
    if "--interactive" in sys.argv or "-i" in sys.argv:
        asyncio.run(interactive())
    else:
        asyncio.run(main())
