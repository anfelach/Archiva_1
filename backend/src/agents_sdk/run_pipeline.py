"""
Agents SDK pipeline backend server for website UI.

Run with:
    cd backend
    export PYTHONPATH=$(pwd)
    python3 -m src.agents_sdk.run_pipeline
"""

import asyncio
import json
import sys

from dotenv import load_dotenv
load_dotenv()

from flask import Flask, request, jsonify
from flask_cors import CORS

# Ensure Windows terminals emit UTF-8 so JSON renders cleanly.
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from agents import Runner
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent

app = Flask(__name__)
CORS(app)

bootstrap_agents_sdk()


def pretty_print(output):
    """Render dict/JSON strings in readable form without altering content."""
    try:
        if isinstance(output, str):
            output = json.loads(output)

        if isinstance(output, dict) and "developer_log" in output:
            print("\n" + "=" * 60)
            print("🔧 DEVELOPER PIPELINE LOG:")
            print("=" * 60)
            print(output.get("developer_log", "N/A"))

            if "safet_metadata" in output:
                print("\n" + "=" * 60)
                print("SAFET METADATA:")
                print("=" * 60)
                safet = output["safet_metadata"]
                print(f"Escalation Required: {safet.get('escalation_required', False)}")
                print(f"Modifications: {len(safet.get('modifications', []))}")
                if safet.get("modifications"):
                    for mod in safet["modifications"]:
                        print(f"  - {mod.get('rule')}: {mod.get('detail')}")

            print("\n" + "=" * 60)
            print("👤 USER OUTPUT:")
            print("=" * 60)
            print(output.get("user_response", "N/A"))
        else:
            print(json.dumps(output, indent=2, ensure_ascii=False))
    except Exception as e:
        print(f"Error rendering output: {e}")
        print(output)


async def run_query_async(query: str):
    """Process a single query through the orchestrator."""
    result = await Runner.run(orchestrator_agent, input=query)
    return result.final_output


def run_query_sync(query: str):
    """Run orchestrator synchronously for Flask route use."""
    return asyncio.run(run_query_async(query))


@app.route("/")
def home():
    return jsonify({
        "message": "Synergistic AI run_pipeline backend is running."
    })


@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        if request.is_json:
            data = request.get_json(silent=True) or {}
            user_query = data.get("question", "").strip()
        else:
            user_query = request.form.get("question", "").strip()

        if not user_query:
            return jsonify({"error": "Question is required."}), 400

        output = run_query_sync(user_query)

        if isinstance(output, str):
            try:
                output = json.loads(output)
            except Exception:
                output = {"user_response": output}

        developer_log = output.get("developer_log", "")
        user_response = output.get("user_response", "")
        safet_metadata = output.get("safet_metadata", {})

        # Optional terminal logging
        print("\n" + "=" * 60)
        print("Query:", user_query)
        print("=" * 60)
        pretty_print(output)

        return jsonify({
            "query": user_query,
            "decision": "COMPLETED",
            "domain": "See developer log",
            "cardio": user_response,
            "general": developer_log,
            "answer": user_response,
            "safety": "This system is for educational purposes only and does not provide medical diagnosis.",
            "evidence": [],
            "guidelines_used": 0,
            "cases_used": 0,
            "developer_log": developer_log,
            "safet_metadata": safet_metadata
        })

    except Exception as e:
        print("BACKEND ERROR:", repr(e))
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5001)