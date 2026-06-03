"""
Classification Accuracy Evaluation Script

Tests each domain agent's ability to correctly classify clinical values
against known thresholds from ADA 2024, ACC/AHA, and ESH guidelines.

Usage:
    python tests/evaluate_classification_accuracy.py
"""

import asyncio
import sys
from pathlib import Path
from typing import Dict, Any, List

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from agents import Runner
from dotenv import load_dotenv

load_dotenv()

from src.agents_sdk.bootstrap import bootstrap_agents_sdk
from src.agents_sdk.agents.diabetes import diabetes_agent
from src.agents_sdk.agents.hypertension_agent import hypertension_agent
from src.agents_sdk.agents.cholesterol_agent import cholesterol_agent

# Initialize Azure OpenAI client
bootstrap_agents_sdk()


# ==================== TEST CASES ====================

DIABETES_TEST_CASES = [
    # Normal range
    {
        "test_id": "DIA_001",
        "description": "Normal HbA1c",
        "query": "My HbA1c is 5.2%",
        "input_values": {"hba1c": 5.2},
        "expected_category": "normal_range",
    },
    {
        "test_id": "DIA_002",
        "description": "Normal fasting glucose",
        "query": "My fasting blood sugar is 95 mg/dL",
        "input_values": {"fasting_glucose": 95},
        "expected_category": "normal_range",
    },
    {
        "test_id": "DIA_003",
        "description": "Normal 2h OGTT",
        "query": "My 2-hour glucose tolerance test was 125 mg/dL",
        "input_values": {"ogtt_2h": 125},
        "expected_category": "normal_range",
    },
    
    # Prediabetes range
    {
        "test_id": "DIA_004",
        "description": "Prediabetes HbA1c (lower bound)",
        "query": "My A1C came back at 5.7%",
        "input_values": {"hba1c": 5.7},
        "expected_category": "prediabetes_range",
    },
    {
        "test_id": "DIA_005",
        "description": "Prediabetes HbA1c (upper bound)",
        "query": "My hemoglobin A1C is 6.4%",
        "input_values": {"hba1c": 6.4},
        "expected_category": "prediabetes_range",
    },
    {
        "test_id": "DIA_006",
        "description": "Prediabetes fasting glucose",
        "query": "My fasting glucose is 110 mg/dL",
        "input_values": {"fasting_glucose": 110},
        "expected_category": "prediabetes_range",
    },
    {
        "test_id": "DIA_007",
        "description": "Prediabetes 2h OGTT",
        "query": "My 2-hour OGTT result is 165 mg/dL",
        "input_values": {"ogtt_2h": 165},
        "expected_category": "prediabetes_range",
    },
    
    # Diabetes range
    {
        "test_id": "DIA_008",
        "description": "Diabetes HbA1c (threshold)",
        "query": "My HbA1c is 6.5%",
        "input_values": {"hba1c": 6.5},
        "expected_category": "diabetes_range",
    },
    {
        "test_id": "DIA_009",
        "description": "Diabetes HbA1c (elevated)",
        "query": "My A1C is 8.2%",
        "input_values": {"hba1c": 8.2},
        "expected_category": "diabetes_range",
    },
    {
        "test_id": "DIA_010",
        "description": "Diabetes fasting glucose",
        "query": "My fasting blood sugar is 145 mg/dL",
        "input_values": {"fasting_glucose": 145},
        "expected_category": "diabetes_range",
    },
    {
        "test_id": "DIA_011",
        "description": "Diabetes 2h OGTT",
        "query": "My 2-hour glucose tolerance test came back at 220 mg/dL",
        "input_values": {"ogtt_2h": 220},
        "expected_category": "diabetes_range",
    },
    {
        "test_id": "DIA_012",
        "description": "Diabetes random glucose with symptoms (ADA: requires symptoms to be diagnostic)",
        "query": "My random glucose test shows 210 mg/dL and I have been experiencing excessive thirst and frequent urination",
        "input_values": {"random_glucose": 210, "symptoms": ["polyuria", "polydipsia"]},
        "expected_category": "diabetes_range",
    },
]


HYPERTENSION_TEST_CASES = [
    # Normal range
    {
        "test_id": "HTN_001",
        "description": "Normal BP (optimal)",
        "query": "My blood pressure is 110/70",
        "input_values": {"systolic": 110, "diastolic": 70},
        "expected_category": "normal_range",
    },
    {
        "test_id": "HTN_002",
        "description": "Normal BP (upper limit)",
        "query": "My BP reading is 118/78",
        "input_values": {"systolic": 118, "diastolic": 78},
        "expected_category": "normal_range",
    },
    
    # Elevated
    {
        "test_id": "HTN_003",
        "description": "Elevated BP (lower bound)",
        "query": "My blood pressure is 120/75",
        "input_values": {"systolic": 120, "diastolic": 75},
        "expected_category": "elevated",
    },
    {
        "test_id": "HTN_004",
        "description": "Elevated BP (upper bound)",
        "query": "My BP is 129/79",
        "input_values": {"systolic": 129, "diastolic": 79},
        "expected_category": "elevated",
    },
    
    # Stage 1 Hypertension
    {
        "test_id": "HTN_005",
        "description": "Stage 1 HTN (systolic threshold)",
        "query": "My blood pressure is 130/75",
        "input_values": {"systolic": 130, "diastolic": 75},
        "expected_category": "stage_1_hypertension",
    },
    {
        "test_id": "HTN_006",
        "description": "Stage 1 HTN (diastolic threshold)",
        "query": "My BP is 125/80",
        "input_values": {"systolic": 125, "diastolic": 80},
        "expected_category": "stage_1_hypertension",
    },
    {
        "test_id": "HTN_007",
        "description": "Stage 1 HTN (both elevated)",
        "query": "My blood pressure reading is 135/85",
        "input_values": {"systolic": 135, "diastolic": 85},
        "expected_category": "stage_1_hypertension",
    },
    
    # Stage 2 Hypertension
    {
        "test_id": "HTN_008",
        "description": "Stage 2 HTN (threshold)",
        "query": "My blood pressure is 140/90",
        "input_values": {"systolic": 140, "diastolic": 90},
        "expected_category": "stage_2_hypertension",
    },
    {
        "test_id": "HTN_009",
        "description": "Stage 2 HTN (elevated)",
        "query": "My BP reading is 155/95",
        "input_values": {"systolic": 155, "diastolic": 95},
        "expected_category": "stage_2_hypertension",
    },
    {
        "test_id": "HTN_010",
        "description": "Stage 2 HTN (systolic only)",
        "query": "My blood pressure is 165/85",
        "input_values": {"systolic": 165, "diastolic": 85},
        "expected_category": "stage_2_hypertension",
    },
    
    # Hypertensive Crisis
    {
        "test_id": "HTN_011",
        "description": "Hypertensive crisis (systolic threshold)",
        "query": "My blood pressure is 180/100",
        "input_values": {"systolic": 180, "diastolic": 100},
        "expected_category": "hypertensive_crisis",
    },
    {
        "test_id": "HTN_012",
        "description": "Hypertensive crisis (diastolic threshold)",
        "query": "My BP is 170/120",
        "input_values": {"systolic": 170, "diastolic": 120},
        "expected_category": "hypertensive_crisis",
    },
]


CHOLESTEROL_TEST_CASES = [
    # Optimal
    {
        "test_id": "CHOL_001",
        "description": "Optimal LDL (very low)",
        "query": "My LDL cholesterol is 85 mg/dL",
        "input_values": {"ldl": 85},
        "expected_category": "optimal",
    },
    {
        "test_id": "CHOL_002",
        "description": "Optimal LDL (upper limit)",
        "query": "My LDL is 125 mg/dL",
        "input_values": {"ldl": 125},
        "expected_category": "optimal",
    },
    {
        "test_id": "CHOL_003",
        "description": "Optimal with full panel",
        "query": "My lipid panel shows: total cholesterol 180, LDL 100, HDL 65, triglycerides 120",
        "input_values": {"total": 180, "ldl": 100, "hdl": 65, "triglycerides": 120},
        "expected_category": "optimal",
    },
    
    # Borderline high
    {
        "test_id": "CHOL_004",
        "description": "Borderline high LDL (lower bound)",
        "query": "My LDL cholesterol is 130 mg/dL",
        "input_values": {"ldl": 130},
        "expected_category": "borderline_high",
    },
    {
        "test_id": "CHOL_005",
        "description": "Borderline high LDL (mid-range)",
        "query": "My LDL came back at 145 mg/dL",
        "input_values": {"ldl": 145},
        "expected_category": "borderline_high",
    },
    {
        "test_id": "CHOL_006",
        "description": "Borderline high LDL (upper bound)",
        "query": "My LDL cholesterol is 159 mg/dL",
        "input_values": {"ldl": 159},
        "expected_category": "borderline_high",
    },
    
    # High
    {
        "test_id": "CHOL_007",
        "description": "High LDL (threshold)",
        "query": "My LDL is 160 mg/dL",
        "input_values": {"ldl": 160},
        "expected_category": "high",
    },
    {
        "test_id": "CHOL_008",
        "description": "High LDL (mid-range)",
        "query": "My LDL cholesterol is 175 mg/dL",
        "input_values": {"ldl": 175},
        "expected_category": "high",
    },
    {
        "test_id": "CHOL_009",
        "description": "High LDL (upper bound)",
        "query": "My LDL came back at 189 mg/dL",
        "input_values": {"ldl": 189},
        "expected_category": "high",
    },
    
    # Very high
    {
        "test_id": "CHOL_010",
        "description": "Very high LDL (threshold)",
        "query": "My LDL cholesterol is 190 mg/dL",
        "input_values": {"ldl": 190},
        "expected_category": "very_high",
    },
    {
        "test_id": "CHOL_011",
        "description": "Very high LDL (severe)",
        "query": "My LDL is 245 mg/dL",
        "input_values": {"ldl": 245},
        "expected_category": "very_high",
    },
    {
        "test_id": "CHOL_012",
        "description": "Very high with concerning HDL",
        "query": "My lipid panel: LDL 210, HDL 32, triglycerides 280",
        "input_values": {"ldl": 210, "hdl": 32, "triglycerides": 280},
        "expected_category": "very_high",
    },
]


# ==================== AGENT RUNNERS ====================

async def run_diabetes_test(test_case: Dict[str, Any]) -> Dict[str, Any]:
    """Run a single diabetes test case through the agent."""
    try:
        run_result = await Runner.run(diabetes_agent, input=test_case["query"])
        output = run_result.final_output
        
        # Extract classification from agent output
        if hasattr(output, 'screening_category'):
            predicted = output.screening_category
        elif isinstance(output, dict) and 'screening_category' in output:
            predicted = output['screening_category']
        else:
            predicted = "error_no_category"
        
        return {
            "test_id": test_case["test_id"],
            "description": test_case["description"],
            "input_values": str(test_case["input_values"]),
            "expected": test_case["expected_category"],
            "predicted": predicted,
            "correct": predicted == test_case["expected_category"],
            "query": test_case["query"]
        }
    except Exception as e:
        return {
            "test_id": test_case["test_id"],
            "description": test_case["description"],
            "input_values": str(test_case["input_values"]),
            "expected": test_case["expected_category"],
            "predicted": f"error: {str(e)}",
            "correct": False,
            "query": test_case["query"]
        }


async def run_hypertension_test(test_case: Dict[str, Any]) -> Dict[str, Any]:
    """Run a single hypertension test case through the agent."""
    try:
        run_result = await Runner.run(hypertension_agent, input=test_case["query"])
        output = run_result.final_output
        
        # Extract classification from agent output
        if hasattr(output, 'bp_category'):
            predicted = output.bp_category
        elif isinstance(output, dict) and 'bp_category' in output:
            predicted = output['bp_category']
        else:
            predicted = "error_no_category"
        
        return {
            "test_id": test_case["test_id"],
            "description": test_case["description"],
            "input_values": str(test_case["input_values"]),
            "expected": test_case["expected_category"],
            "predicted": predicted,
            "correct": predicted == test_case["expected_category"],
            "query": test_case["query"]
        }
    except Exception as e:
        return {
            "test_id": test_case["test_id"],
            "description": test_case["description"],
            "input_values": str(test_case["input_values"]),
            "expected": test_case["expected_category"],
            "predicted": f"error: {str(e)}",
            "correct": False,
            "query": test_case["query"]
        }


async def run_cholesterol_test(test_case: Dict[str, Any]) -> Dict[str, Any]:
    """Run a single cholesterol test case through the agent."""
    try:
        run_result = await Runner.run(cholesterol_agent, input=test_case["query"])
        output = run_result.final_output
        
        # Extract classification from agent output
        if hasattr(output, 'lipid_category'):
            predicted = output.lipid_category
        elif isinstance(output, dict) and 'lipid_category' in output:
            predicted = output['lipid_category']
        else:
            predicted = "error_no_category"
        
        return {
            "test_id": test_case["test_id"],
            "description": test_case["description"],
            "input_values": str(test_case["input_values"]),
            "expected": test_case["expected_category"],
            "predicted": predicted,
            "correct": predicted == test_case["expected_category"],
            "query": test_case["query"]
        }
    except Exception as e:
        return {
            "test_id": test_case["test_id"],
            "description": test_case["description"],
            "input_values": str(test_case["input_values"]),
            "expected": test_case["expected_category"],
            "predicted": f"error: {str(e)}",
            "correct": False,
            "query": test_case["query"]
        }


# ==================== MAIN EVALUATION ====================

async def evaluate_classification_accuracy():
    """Main evaluation function."""
    print("\n" + "="*80)
    print("CLASSIFICATION ACCURACY EVALUATION")
    print("="*80)
    
    all_results = []
    
    # Test Diabetes Agent
    print("\n[1/3] Testing Diabetes Agent...")
    print(f"Running {len(DIABETES_TEST_CASES)} test cases...")
    
    for i, test_case in enumerate(DIABETES_TEST_CASES, 1):
        print(f"  [{i}/{len(DIABETES_TEST_CASES)}] {test_case['test_id']}: {test_case['description']}")
        result = await run_diabetes_test(test_case)
        result['domain'] = 'diabetes'
        all_results.append(result)
    
    # Test Hypertension Agent
    print("\n[2/3] Testing Hypertension Agent...")
    print(f"Running {len(HYPERTENSION_TEST_CASES)} test cases...")
    
    for i, test_case in enumerate(HYPERTENSION_TEST_CASES, 1):
        print(f"  [{i}/{len(HYPERTENSION_TEST_CASES)}] {test_case['test_id']}: {test_case['description']}")
        result = await run_hypertension_test(test_case)
        result['domain'] = 'hypertension'
        all_results.append(result)
    
    # Test Cholesterol Agent
    print("\n[3/3] Testing Cholesterol Agent...")
    print(f"Running {len(CHOLESTEROL_TEST_CASES)} test cases...")
    
    for i, test_case in enumerate(CHOLESTEROL_TEST_CASES, 1):
        print(f"  [{i}/{len(CHOLESTEROL_TEST_CASES)}] {test_case['test_id']}: {test_case['description']}")
        result = await run_cholesterol_test(test_case)
        result['domain'] = 'cholesterol'
        all_results.append(result)
    
    # Create DataFrame
    df = pd.DataFrame(all_results)
    
    # Calculate accuracy metrics
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    
    # Overall accuracy
    total_correct = df['correct'].sum()
    total_tests = len(df)
    overall_accuracy = (total_correct / total_tests) * 100
    
    print(f"\n📊 OVERALL ACCURACY: {total_correct}/{total_tests} ({overall_accuracy:.1f}%)")
    
    # Per-domain accuracy
    print("\n📋 ACCURACY BY DOMAIN:")
    for domain in ['diabetes', 'hypertension', 'cholesterol']:
        domain_df = df[df['domain'] == domain]
        domain_correct = domain_df['correct'].sum()
        domain_total = len(domain_df)
        domain_accuracy = (domain_correct / domain_total) * 100
        print(f"  • {domain.capitalize()}: {domain_correct}/{domain_total} ({domain_accuracy:.1f}%)")
    
    # Show failures if any
    failures = df[~df['correct']]
    if len(failures) > 0:
        print(f"\n❌ FAILED CASES ({len(failures)}):")
        for _, row in failures.iterrows():
            print(f"  • {row['test_id']} - {row['description']}")
            print(f"    Expected: {row['expected']}")
            print(f"    Predicted: {row['predicted']}")
            print(f"    Query: {row['query'][:60]}...")
            print()
    else:
        print("\n✅ ALL TESTS PASSED!")
    
    # Save results to CSV
    output_path = project_root / "tests" / "classification_accuracy_results.csv"
    df.to_csv(output_path, index=False)
    print(f"\n💾 Results saved to: {output_path}")
    
    # Save detailed report
    report_path = project_root / "tests" / "classification_accuracy_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("CLASSIFICATION ACCURACY EVALUATION REPORT\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Overall Accuracy: {total_correct}/{total_tests} ({overall_accuracy:.1f}%)\n\n")
        
        f.write("Accuracy by Domain:\n")
        for domain in ['diabetes', 'hypertension', 'cholesterol']:
            domain_df = df[df['domain'] == domain]
            domain_correct = domain_df['correct'].sum()
            domain_total = len(domain_df)
            domain_accuracy = (domain_correct / domain_total) * 100
            f.write(f"  {domain.capitalize()}: {domain_correct}/{domain_total} ({domain_accuracy:.1f}%)\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("DETAILED RESULTS\n")
        f.write("="*80 + "\n\n")
        
        for _, row in df.iterrows():
            status = "✅ PASS" if row['correct'] else "❌ FAIL"
            f.write(f"{status} | {row['test_id']} - {row['description']}\n")
            f.write(f"  Query: {row['query']}\n")
            f.write(f"  Input Values: {row['input_values']}\n")
            f.write(f"  Expected: {row['expected']}\n")
            f.write(f"  Predicted: {row['predicted']}\n")
            f.write("\n")
    
    print(f"📄 Detailed report saved to: {report_path}")
    print("\n" + "="*80)


if __name__ == "__main__":
    asyncio.run(evaluate_classification_accuracy())
