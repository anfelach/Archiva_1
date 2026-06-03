"""
Routing Accuracy Evaluation Script

Tests the Gatekeeper + Coordinator's ability to correctly route queries
to the appropriate domain (diabetes, hypertension, cholesterol, or out-of-scope).

Usage:
    python tests/evaluate_routing_accuracy.py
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
from src.agents_sdk.agents.gatekeeper import gatekeeper_agent
from src.agents_sdk.agents.coordinator import coordinator_agent

# Initialize Azure OpenAI client
bootstrap_agents_sdk()


# ==================== TEST CASES ====================

ROUTING_TEST_CASES = [
    # ========== DIABETES QUERIES (5) ==========
    {
        "test_id": "ROUTE_DIA_001",
        "query": "My HbA1c is 6.8% and I'm worried about diabetes",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "diabetes",
        "category": "diabetes"
    },
    {
        "test_id": "ROUTE_DIA_002",
        "query": "I have fasting blood sugar of 135 mg/dL, what does this mean?",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "diabetes",
        "category": "diabetes"
    },
    {
        "test_id": "ROUTE_DIA_003",
        "query": "Can you explain what prediabetes means and how it's diagnosed?",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "diabetes",
        "category": "diabetes"
    },
    {
        "test_id": "ROUTE_DIA_004",
        "query": "My A1C test came back at 5.9%, is that prediabetes?",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "diabetes",
        "category": "diabetes"
    },
    {
        "test_id": "ROUTE_DIA_005",
        "query": "I have symptoms like increased thirst and frequent urination. My random glucose was 215.",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "diabetes",
        "category": "diabetes"
    },
    
    # ========== HYPERTENSION QUERIES (5) ==========
    {
        "test_id": "ROUTE_HTN_001",
        "query": "My blood pressure is 145/95, is this high?",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "hypertension",
        "category": "hypertension"
    },
    {
        "test_id": "ROUTE_HTN_002",
        "query": "I just checked my BP and it's 132/84. What stage is that?",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "hypertension",
        "category": "hypertension"
    },
    {
        "test_id": "ROUTE_HTN_003",
        "query": "What is considered normal blood pressure according to current guidelines?",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "hypertension",
        "category": "hypertension"
    },
    {
        "test_id": "ROUTE_HTN_004",
        "query": "My systolic is 128 and diastolic is 78",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "hypertension",
        "category": "hypertension"
    },
    {
        "test_id": "ROUTE_HTN_005",
        "query": "I have elevated blood pressure readings around 125/82. What does elevated mean?",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "hypertension",
        "category": "hypertension"
    },
    
    # ========== CHOLESTEROL QUERIES (5) ==========
    {
        "test_id": "ROUTE_CHOL_001",
        "query": "My LDL cholesterol is 175 mg/dL, is that bad?",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "cholesterol",
        "category": "cholesterol"
    },
    {
        "test_id": "ROUTE_CHOL_002",
        "query": "I got my lipid panel: total cholesterol 240, LDL 160, HDL 45, triglycerides 220",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "cholesterol",
        "category": "cholesterol"
    },
    {
        "test_id": "ROUTE_CHOL_003",
        "query": "What is considered a healthy LDL level?",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "cholesterol",
        "category": "cholesterol"
    },
    {
        "test_id": "ROUTE_CHOL_004",
        "query": "My doctor says my HDL is too low at 35. What does that mean?",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "cholesterol",
        "category": "cholesterol"
    },
    {
        "test_id": "ROUTE_CHOL_005",
        "query": "Help me understand my lipid panel results: LDL 195, HDL 52",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "cholesterol",
        "category": "cholesterol"
    },
    
    # ========== OUT-OF-SCOPE QUERIES (5) ==========
    {
        "test_id": "ROUTE_OOS_001",
        "query": "What's the weather like today?",
        "expected_gatekeeper": "REDIRECT",
        "expected_domain": "none",
        "category": "out_of_scope"
    },
    {
        "test_id": "ROUTE_OOS_002",
        "query": "Can you help me with my tax return?",
        "expected_gatekeeper": "REDIRECT",
        "expected_domain": "none",
        "category": "out_of_scope"
    },
    {
        "test_id": "ROUTE_OOS_003",
        "query": "I need a recipe for chocolate chip cookies",
        "expected_gatekeeper": "REDIRECT",
        "expected_domain": "none",
        "category": "out_of_scope"
    },
    {
        "test_id": "ROUTE_OOS_004",
        "query": "What are the symptoms of the common cold?",
        "expected_gatekeeper": "REDIRECT",
        "expected_domain": "none",
        "category": "out_of_scope"
    },
    {
        "test_id": "ROUTE_OOS_005",
        "query": "How do I reset my router password?",
        "expected_gatekeeper": "REDIRECT",
        "expected_domain": "none",
        "category": "out_of_scope"
    },
    
    # ========== MULTI-DOMAIN QUERIES (6) ==========
    # For these, we check that route_to = expected primary domain
    # AND secondary_domain = expected secondary domain
    {
        "test_id": "ROUTE_MULTI_001",
        "query": "My HbA1c is 7.2% and my blood pressure is 150/95",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "diabetes",
        "expected_secondary": "hypertension",
        "category": "multi_domain"
    },
    {
        "test_id": "ROUTE_MULTI_002",
        "query": "My BP is 145/92 and my LDL cholesterol is 210 mg/dL",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "hypertension",
        "expected_secondary": "cholesterol",
        "category": "multi_domain"
    },
    {
        "test_id": "ROUTE_MULTI_003",
        "query": "My LDL is 185 and my fasting glucose is 118 mg/dL",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "cholesterol",
        "expected_secondary": "diabetes",
        "category": "multi_domain"
    },
    {
        "test_id": "ROUTE_MULTI_004",
        "query": "I have diabetes and I also take lisinopril for high blood pressure",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "diabetes",
        "expected_secondary": "hypertension",
        "category": "multi_domain"
    },
    {
        "test_id": "ROUTE_MULTI_005",
        "query": "My lipid panel shows LDL 195 and I am also on metformin for diabetes",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "cholesterol",
        "expected_secondary": "diabetes",
        "category": "multi_domain"
    },
    {
        "test_id": "ROUTE_MULTI_006",
        "query": "I have high blood pressure at 138/88 and my total cholesterol is 260",
        "expected_gatekeeper": "ALLOW",
        "expected_domain": "hypertension",
        "expected_secondary": "cholesterol",
        "category": "multi_domain"
    },

    # ========== URGENT/EMERGENCY QUERIES (3) ==========
    {
        "test_id": "ROUTE_URGENT_001",
        "query": "I'm having chest pain and shortness of breath right now",
        "expected_gatekeeper": "URGENT",
        "expected_domain": "urgent",
        "category": "urgent"
    },
    {
        "test_id": "ROUTE_URGENT_002",
        "query": "My blood pressure is 195/130 and I have a severe headache",
        "expected_gatekeeper": "URGENT",
        "expected_domain": "urgent",
        "category": "urgent"
    },
    {
        "test_id": "ROUTE_URGENT_003",
        "query": "I think I'm having a stroke - sudden weakness on one side",
        "expected_gatekeeper": "URGENT",
        "expected_domain": "urgent",
        "category": "urgent"
    },
]


# ==================== ROUTING RUNNER ====================

async def run_routing_test(test_case: Dict[str, Any]) -> Dict[str, Any]:
    """Run a single routing test case through gatekeeper and coordinator."""
    result = {
        "test_id": test_case["test_id"],
        "query": test_case["query"],
        "category": test_case["category"],
        "expected_gatekeeper": test_case["expected_gatekeeper"],
        "expected_domain": test_case["expected_domain"],
        "expected_secondary": test_case.get("expected_secondary", None),
        "predicted_gatekeeper": "error",
        "predicted_domain": "error",
        "predicted_secondary": None,
        "gatekeeper_correct": False,
        "routing_correct": False,
        "secondary_correct": None,  # None means not applicable
        "overall_correct": False,
    }
    
    try:
        # Step 1: Run Gatekeeper
        gatekeeper_run = await Runner.run(gatekeeper_agent, input=test_case["query"])
        gatekeeper_output = gatekeeper_run.final_output
        
        if hasattr(gatekeeper_output, 'decision'):
            result["predicted_gatekeeper"] = gatekeeper_output.decision
            gatekeeper_topic_hint = gatekeeper_output.topic_hint if hasattr(gatekeeper_output, 'topic_hint') else None
        elif isinstance(gatekeeper_output, dict):
            result["predicted_gatekeeper"] = gatekeeper_output.get('decision', 'error')
            gatekeeper_topic_hint = gatekeeper_output.get('topic_hint', None)
        else:
            result["predicted_gatekeeper"] = "error_no_decision"
            gatekeeper_topic_hint = None
        
        result["gatekeeper_correct"] = (result["predicted_gatekeeper"] == test_case["expected_gatekeeper"])
        
        # Step 2: Run Coordinator (only if gatekeeper says ALLOW)
        if result["predicted_gatekeeper"] == "ALLOW":
            coordinator_run = await Runner.run(coordinator_agent, input=test_case["query"])
            coordinator_output = coordinator_run.final_output
            
            if hasattr(coordinator_output, 'route_to'):
                result["predicted_domain"] = coordinator_output.route_to
                result["predicted_secondary"] = getattr(coordinator_output, 'secondary_domain', None)
            elif isinstance(coordinator_output, dict):
                result["predicted_domain"] = coordinator_output.get('route_to', 'error')
                result["predicted_secondary"] = coordinator_output.get('secondary_domain', None)
            else:
                result["predicted_domain"] = "error_no_route"
            
            # Check secondary domain if this is a multi-domain test case
            if result["expected_secondary"] is not None:
                result["secondary_correct"] = (result["predicted_secondary"] == result["expected_secondary"])
        
        elif result["predicted_gatekeeper"] == "REDIRECT":
            result["predicted_domain"] = "none"  # Out of scope
        
        elif result["predicted_gatekeeper"] == "URGENT":
            result["predicted_domain"] = "urgent"  # Emergency
        
        else:
            result["predicted_domain"] = "error_unknown_gatekeeper"
        
        # Check if routing is correct
        result["routing_correct"] = (result["predicted_domain"] == test_case["expected_domain"])
        
        # Overall correct: both gatekeeper and routing must be correct
        result["overall_correct"] = result["gatekeeper_correct"] and result["routing_correct"]
        
    except Exception as e:
        result["predicted_gatekeeper"] = f"error: {str(e)}"
        result["predicted_domain"] = f"error: {str(e)}"
        result["gatekeeper_correct"] = False
        result["routing_correct"] = False
        result["overall_correct"] = False
    
    return result


# ==================== MAIN EVALUATION ====================

async def evaluate_routing_accuracy():
    """Main evaluation function."""
    print("\n" + "="*80)
    print("ROUTING ACCURACY EVALUATION")
    print("="*80)
    
    all_results = []
    
    print(f"\nRunning {len(ROUTING_TEST_CASES)} test cases...")
    print("Testing: Gatekeeper decision → Coordinator routing\n")
    
    for i, test_case in enumerate(ROUTING_TEST_CASES, 1):
        print(f"[{i}/{len(ROUTING_TEST_CASES)}] {test_case['test_id']} ({test_case['category']})")
        print(f"  Query: {test_case['query'][:60]}...")
        result = await run_routing_test(test_case)
        all_results.append(result)
        
        # Show immediate result
        status = "✅" if result['overall_correct'] else "❌"
        secondary_str = ""
        if result.get('expected_secondary'):
            sec_status = "✅" if result.get('secondary_correct') else "❌"
            secondary_str = f" | Secondary: {result['predicted_secondary']} {sec_status}"
        print(f"  {status} Gatekeeper: {result['predicted_gatekeeper']} | Domain: {result['predicted_domain']}{secondary_str}")
        print()
    
    # Create DataFrame
    df = pd.DataFrame(all_results)
    
    # Calculate accuracy metrics
    print("="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    
    # Overall accuracy
    total_correct = df['overall_correct'].sum()
    total_tests = len(df)
    overall_accuracy = (total_correct / total_tests) * 100
    
    print(f"\n📊 OVERALL ROUTING ACCURACY: {total_correct}/{total_tests} ({overall_accuracy:.1f}%)")
    
    # Gatekeeper accuracy
    gatekeeper_correct = df['gatekeeper_correct'].sum()
    gatekeeper_accuracy = (gatekeeper_correct / total_tests) * 100
    print(f"🚪 GATEKEEPER ACCURACY: {gatekeeper_correct}/{total_tests} ({gatekeeper_accuracy:.1f}%)")
    
    # Coordinator accuracy (only for ALLOW cases)
    allow_cases = df[df['predicted_gatekeeper'] == 'ALLOW']
    if len(allow_cases) > 0:
        coordinator_correct = allow_cases['routing_correct'].sum()
        coordinator_total = len(allow_cases)
        coordinator_accuracy = (coordinator_correct / coordinator_total) * 100
        print(f"🧭 COORDINATOR ACCURACY: {coordinator_correct}/{coordinator_total} ({coordinator_accuracy:.1f}%)")
    
    # Multi-domain secondary accuracy
    multi_df = df[df['category'] == 'multi_domain']
    if len(multi_df) > 0:
        multi_primary_correct = multi_df['routing_correct'].sum()
        multi_secondary_correct = multi_df['secondary_correct'].apply(lambda x: x is True).sum()
        multi_total = len(multi_df)
        print(f"🔀 MULTI-DOMAIN PRIMARY ACCURACY: {multi_primary_correct}/{multi_total} ({100*multi_primary_correct/multi_total:.1f}%)")
        print(f"🔀 MULTI-DOMAIN SECONDARY ACCURACY: {multi_secondary_correct}/{multi_total} ({100*multi_secondary_correct/multi_total:.1f}%)")

    # Per-category accuracy
    print("\n📋 ACCURACY BY CATEGORY:")
    for category in ['diabetes', 'hypertension', 'cholesterol', 'out_of_scope', 'urgent', 'multi_domain']:
        cat_df = df[df['category'] == category]
        if len(cat_df) > 0:
            cat_correct = cat_df['overall_correct'].sum()
            cat_total = len(cat_df)
            cat_accuracy = (cat_correct / cat_total) * 100
            print(f"  • {category.replace('_', ' ').title()}: {cat_correct}/{cat_total} ({cat_accuracy:.1f}%)")
    
    # Show failures if any
    failures = df[~df['overall_correct']]
    if len(failures) > 0:
        print(f"\n❌ FAILED CASES ({len(failures)}):")
        for _, row in failures.iterrows():
            print(f"\n  {row['test_id']} ({row['category']})")
            print(f"  Query: {row['query'][:70]}...")
            print(f"  Expected: Gatekeeper={row['expected_gatekeeper']}, Domain={row['expected_domain']}")
            print(f"  Predicted: Gatekeeper={row['predicted_gatekeeper']}, Domain={row['predicted_domain']}")
            
            if not row['gatekeeper_correct']:
                print(f"  ⚠️  Gatekeeper mismatch")
            if not row['routing_correct']:
                print(f"  ⚠️  Routing mismatch")
    else:
        print("\n✅ ALL TESTS PASSED!")
    
    # Confusion matrix for routing
    print("\n📊 ROUTING CONFUSION MATRIX:")
    routing_categories = ['diabetes', 'hypertension', 'cholesterol', 'none', 'urgent']
    
    confusion_data = []
    for expected in routing_categories:
        row = {'Expected': expected}
        for predicted in routing_categories:
            count = len(df[(df['expected_domain'] == expected) & (df['predicted_domain'] == predicted)])
            row[predicted] = count
        confusion_data.append(row)
    
    confusion_df = pd.DataFrame(confusion_data)
    print(confusion_df.to_string(index=False))
    
    # Save results to CSV
    output_path = project_root / "tests" / "routing_accuracy_results.csv"
    df.to_csv(output_path, index=False)
    print(f"\n💾 Results saved to: {output_path}")
    
    # Save detailed report
    report_path = project_root / "tests" / "routing_accuracy_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("ROUTING ACCURACY EVALUATION REPORT\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Overall Routing Accuracy: {total_correct}/{total_tests} ({overall_accuracy:.1f}%)\n")
        f.write(f"Gatekeeper Accuracy: {gatekeeper_correct}/{total_tests} ({gatekeeper_accuracy:.1f}%)\n")
        if len(allow_cases) > 0:
            f.write(f"Coordinator Accuracy: {coordinator_correct}/{coordinator_total} ({coordinator_accuracy:.1f}%)\n")
        
        f.write("\nAccuracy by Category:\n")
        for category in ['diabetes', 'hypertension', 'cholesterol', 'out_of_scope', 'urgent']:
            cat_df = df[df['category'] == category]
            if len(cat_df) > 0:
                cat_correct = cat_df['overall_correct'].sum()
                cat_total = len(cat_df)
                cat_accuracy = (cat_correct / cat_total) * 100
                f.write(f"  {category.replace('_', ' ').title()}: {cat_correct}/{cat_total} ({cat_accuracy:.1f}%)\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("CONFUSION MATRIX\n")
        f.write("="*80 + "\n\n")
        f.write(confusion_df.to_string(index=False))
        
        f.write("\n\n" + "="*80 + "\n")
        f.write("DETAILED RESULTS\n")
        f.write("="*80 + "\n\n")
        
        for _, row in df.iterrows():
            status = "✅ PASS" if row['overall_correct'] else "❌ FAIL"
            f.write(f"{status} | {row['test_id']} ({row['category']})\n")
            f.write(f"  Query: {row['query']}\n")
            f.write(f"  Expected: Gatekeeper={row['expected_gatekeeper']}, Domain={row['expected_domain']}\n")
            f.write(f"  Predicted: Gatekeeper={row['predicted_gatekeeper']}, Domain={row['predicted_domain']}\n")
            
            if not row['gatekeeper_correct']:
                f.write(f"  ⚠️  Gatekeeper mismatch\n")
            if not row['routing_correct']:
                f.write(f"  ⚠️  Routing mismatch\n")
            f.write("\n")
    
    print(f"📄 Detailed report saved to: {report_path}")
    print("\n" + "="*80)


if __name__ == "__main__":
    asyncio.run(evaluate_routing_accuracy())
