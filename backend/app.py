from dotenv import load_dotenv
load_dotenv()

import asyncio
import sys
from pathlib import Path

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Make sure project root is on the path so src.* imports work
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flask import Flask, request, jsonify, session
from flask_cors import CORS

from agents import Runner
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent
from src.agents_sdk.run_pipeline import parse_output

app = Flask(__name__)
app.secret_key = "ragbase-session-key"
CORS(app, supports_credentials=True, origins=[
    "http://127.0.0.1:5500", "http://localhost:5500",
    "http://localhost:5173", "http://127.0.0.1:5173",
    "http://localhost:8080", "http://127.0.0.1:8080",
])

bootstrap_agents_sdk()


@app.route("/")
def home():
    return jsonify({"message": "RAGBASE backend is running."})


@app.route("/reset", methods=["POST"])
def reset():
    session.pop("history", None)
    session.pop("active_domain", None)
    return jsonify({"message": "Conversation reset."})


@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        user_query = ""
        history = []

        if request.is_json:
            data = request.get_json(silent=True) or {}
            user_query = data.get("question", "").strip()
            history = data.get("history", [])
        else:
            user_query = request.form.get("question", "").strip()
            import json as _json
            raw_history = request.form.get("history", "[]")
            try:
                history = _json.loads(raw_history)
            except Exception:
                history = []

        if not user_query:
            return jsonify({"error": "Question is required."}), 400

        # Append current user message to history
        history.append({"role": "user", "content": user_query})

        # Build conversation string (same as interactive() in run_pipeline.py)
        conversation = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in history
        )

        # If a prior turn established a domain, prepend context note
        import re as _re
        active_domain = None
        for m in history[:-1]:
            if m["role"] == "assistant":
                dm = _re.search(r"route_to=(\w+)", m.get("content", ""))
                if dm and dm.group(1) in ("diabetes", "hypertension", "cholesterol"):
                    active_domain = dm.group(1)

        if len(history) > 1 and active_domain:
            conversation = (
                f"[SYSTEM NOTE: This is an ongoing consultation about {active_domain}. "
                f"The user's latest message is a follow-up in this conversation.]\n\n"
                + conversation
            )

        # Run the full pipeline
        result = asyncio.run(Runner.run(orchestrator_agent, input=conversation))
        parsed = parse_output(result.final_output)

        if not parsed or not isinstance(parsed, dict):
            return jsonify({"error": "Pipeline returned no output."}), 500

        user_response = parsed.get("user_response", "").strip().replace("\\n", "\n")
        safet = parsed.get("safet_metadata") or {}
        escalated = bool(safet.get("escalation_required", False))
        evidence = parsed.get("evidence", [])

        # Append assistant response to history for frontend to store
        history.append({"role": "assistant", "content": user_response})

        # Serialize evidence for the frontend
        clean_evidence = []
        for e in evidence:
            if hasattr(e, "model_dump"):
                e = e.model_dump()
            if isinstance(e, dict):
                clean_evidence.append({
                    "text":        e.get("text", ""),
                    "source":      e.get("source", ""),
                    "title":       e.get("title", ""),
                    "org":         e.get("org", ""),
                    "org_full":    e.get("org_full", ""),
                    "url":         e.get("url", ""),
                    "score":       e.get("score", 0),
                    "index_label": e.get("index_label", ""),
                    "page_start":  e.get("page_start"),
                    "page_end":    e.get("page_end"),
                })

        return jsonify({
            "query":         user_query,
            "answer":        user_response,
            "escalated":     escalated,
            "evidence":      clean_evidence,
            "developer_log": parsed.get("developer_log", ""),
            "history":       history,
        })

    except Exception as e:
        print("BACKEND ERROR:", repr(e))
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5001, use_reloader=False)
