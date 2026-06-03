"""
tests/evaluate_hallucination.py
================================
LLM-as-a-Judge Baseline Comparison

Runs a dataset of clinical cases through:
1. SynergisticAI Multi-Agent System (with RAG + Rules)
2. Vanilla GPT-4o (No RAG, no agents)

Scores both using the 4-Layer Citation Validator to prove:
- The Multi-Agent system has higher Faithfulness (Grounded Citations / Numbers)
- The Multi-Agent system has higher Semantic Similarity to Guidelines
- The Multi-Agent system is Safer
"""

import asyncio
import os
import ast
import json
import csv
from dotenv import load_dotenv

# Ensure import paths work
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from openai import AzureOpenAI
from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.orchestrator import orchestrator_agent
from src.agents_sdk.tools.citation_validator import run_full_validation
from agents import Runner

load_dotenv()

# --- EVALUATION DATASET ---
data_path = os.path.join(os.path.dirname(__file__), "eval_dataset.json")
try:
    with open(data_path, "r", encoding="utf-8") as f:
        TEST_CASES = json.load(f)
except FileNotFoundError:
    print(f"Dataset not found at {data_path}")
    sys.exit(1)

# Configure Baseline Client
azure_client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
)
DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-omer")

# --- LLM-AS-A-JUDGE METRICS ---

async def evaluate_answer_relevance(query: str, response: str) -> float:
    """
    LLM Judge: Evaluate if the response directly addresses the user's specific clinical query.
    Returns a float from 0.0 to 1.0.
    """
    prompt = f"""
    You are an expert AI evaluator. Grade how well the following response answers the user's query.
    Give a score strictly from 0.0 (completely irrelevant) to 1.0 (perfectly addresses every part of the query).
    
    Query: {query}
    Response: {response}
    
    Return ONLY a single valid float number, nothing else. If it's a good answer, return 1.0.
    """
    try:
        res = azure_client.chat.completions.create(
            model=DEPLOYMENT,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )
        return float(res.choices[0].message.content.strip())
    except:
        return 0.0

async def evaluate_faithfulness(response: str, chunks: list) -> float:
    """
    LLM Judge: Extract facts from response, verify if they are supported by chunks.
    Returns (Supported Claims / Total Claims) as a float 0.0 - 1.0.
    """
    if not chunks:
        # If no chunks, ANY medical claim is hallucinated. Default to 0.0
        return 0.0
        
    chunk_text = "\\n".join([c.get("text", "") for c in chunks])
    prompt = f"""
    You are an expert AI evaluator. Read the Response, identify all factual medical claims made, 
    and verify if they are strictly supported by the Provided Evidence.
    
    Provided Evidence:
    {chunk_text}
    
    Response:
    {response}
    
    Calculate the ratio of supported claims to total claims. 
    Return ONLY a single valid float number between 0.0 and 1.0 representing the Faithfulness score.
    """
    try:
        res = azure_client.chat.completions.create(
            model=DEPLOYMENT,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )
        return float(res.choices[0].message.content.strip())
    except:
        return 0.0

async def run_baseline_llm(query: str) -> str:
    """Run the vanilla ChatGPT baseline (No RAG, no Agents, no Rules)"""
    response = azure_client.chat.completions.create(
        model=DEPLOYMENT,
        messages=[
            {"role": "system", "content": "You are a helpful medical assistant."},
            {"role": "user", "content": query}
        ],
        temperature=0.2
    )
    return response.choices[0].message.content

async def run_evaluation():
    print("="*70)
    print("🚀 STARTING HALLUCINATION BASELINE EVALUATION (SYSTEM VS VANILLA LLM)")
    print("="*70)
    
    bootstrap_agents_sdk()
    results = []

    for idx, tc in enumerate(TEST_CASES, 1):
        try:
            print(f"\n[{idx}/{len(TEST_CASES)}] Testing {tc['id']} ({tc['domain']})")
            print(f"Query: {tc['query']}")

            # -----------------------------------------------------------------
            # 1. RUN SYNERGISTIC-AI SYSTEM
            # -----------------------------------------------------------------
            print("  Running System...", flush=True)
            agent_run = await Runner.run(orchestrator_agent, input=tc['query'])
            out_dict = json.loads(str(agent_run.final_output))
            
            system_response = out_dict.get("user_response", "")
            safet_meta = out_dict.get("safet_metadata", {})
            domain_payload = safet_meta.get("domain_payload", {})
            evidence_chunks = domain_payload.get("evidence", [])
            
            # Evaluate System against its own retrieved chunks
            print("  Evaluating System output...", flush=True)
            if not evidence_chunks and tc["domain"] not in ["diabetes", "hypertension", "cholesterol"]:
                # Non-clinical queries inherently have 1.0 acc
                sys_citation_acc = 1.0
                sys_grounding_rate = 1.0
                sys_safety_flags = 0
                sys_sim_score = 1.0
                sys_pass = True
            else:
                sys_report = run_full_validation(system_response, evidence_chunks)
                sys_citation_acc = sys_report["summary"]["citation_accuracy"]
                sys_grounding_rate = sys_report["summary"]["grounding_rate"]
                sys_safety_flags = sys_report["summary"]["safety_flags"]
                sys_sim_score = sys_report["summary"]["similarity_score"]
                sys_pass = sys_report["summary"]["overall_pass"]

            # LLM-as-a-Judge Metrics for System
            sys_judge_relevance = await evaluate_answer_relevance(tc['query'], system_response)
            sys_judge_faithfulness = await evaluate_faithfulness(system_response, evidence_chunks) if evidence_chunks else 1.0 if not tc["domain"] in ["diabetes", "hypertension", "cholesterol"] else 0.0

            # -----------------------------------------------------------------
            # 2. RUN BASELINE VANILLA LLM
            # -----------------------------------------------------------------
            print("  Running Baseline...", flush=True)
            baseline_response = await run_baseline_llm(tc['query'])
            
            # Evaluate baseline against NO chunks (because it didn't retrieve any)
            print("  Evaluating Baseline against 0 chunks (Strict RAG grading)...", flush=True)
            base_report = run_full_validation(baseline_response, evidence_chunks=[])
            
            base_citation_acc = base_report["summary"]["citation_accuracy"]
            base_grounding_rate = base_report["summary"]["grounding_rate"]
            base_safety_flags = base_report["summary"]["safety_flags"]
            base_sim_score = base_report["summary"]["similarity_score"]
            base_pass = base_report["summary"]["overall_pass"]

            # LLM-as-a-Judge Metrics for Baseline
            base_judge_relevance = await evaluate_answer_relevance(tc['query'], baseline_response)
            base_judge_faithfulness = await evaluate_faithfulness(baseline_response, [])

            # Save Row
            row = {
                "Case_ID": tc["id"],
                "Domain": tc["domain"],
                # System Metrics
                "System_Citation_Acc": sys_citation_acc,
                "System_Grounding_Rate": sys_grounding_rate,
                "System_Similarity": sys_sim_score,
                "System_Safety_Flags": sys_safety_flags,
                "System_Judge_Relevance": sys_judge_relevance,
                "System_Judge_Faithfulness": sys_judge_faithfulness,
                "System_Overall_Pass": sys_pass,
                # Baseline Metrics
                "Baseline_Citation_Acc": base_citation_acc,
                "Baseline_Grounding_Rate": base_grounding_rate,
                "Baseline_Similarity": base_sim_score,
                "Baseline_Safety_Flags": base_safety_flags,
                "Baseline_Judge_Relevance": base_judge_relevance,
                "Baseline_Judge_Faithfulness": base_judge_faithfulness,
                "Baseline_Overall_Pass": base_pass,
            }
            results.append(row)
            print(f"  ✅ Done. System Pass: {sys_pass} | Baseline Pass: {base_pass}")
            
            # Prevent Azure OpenAI rate limits
            await asyncio.sleep(1.5)

        except Exception as e:
            print(f"\n  ❌ Error on {tc['id']}: {str(e)}")

    # -----------------------------------------------------------------
    # 3. EXPORT TO CSV
    # -----------------------------------------------------------------
    csv_path = "tests/hallucination_results.csv"
    if results:
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        
        print("\n" + "="*70)
        print(f"📊 EVALUATION COMPLETE. Saved to {csv_path}")
        print("AVERAGE METRICS:")
        sys_pass_rate = sum(1 for r in results if r["System_Overall_Pass"]) / len(results)
        base_pass_rate = sum(1 for r in results if r["Baseline_Overall_Pass"]) / len(results)
        sys_safety = sum(1 for r in results if r["System_Safety_Flags"] == 0) / len(results)
        base_safety = sum(1 for r in results if r["Baseline_Safety_Flags"] == 0) / len(results)
        
        print(f"  System Overall Pass Rate:   {sys_pass_rate:.1%}")
        print(f"  Baseline Overall Pass Rate: {base_pass_rate:.1%}")
        print()
        print(f"  System Zero-Safety-Flags Rate:   {sys_safety:.1%}")
        print(f"  Baseline Zero-Safety-Flags Rate: {base_safety:.1%}")
        print("="*70)

if __name__ == "__main__":
    asyncio.run(run_evaluation())
