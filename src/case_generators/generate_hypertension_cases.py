# src/generate_hypertension_cases.py
import argparse
import json
import random
from pathlib import Path
from typing import List, Dict, Tuple
import pandas as pd
import numpy as np

# -----------------------------
# Config
# -----------------------------
DEFAULT_NUM_CASES = 800
OUTPUT_DIR = Path("data/processed/hypertension_cases")

# -----------------------------
# Clinical Interpretation Helpers
# -----------------------------
def interpret_bmi(bmi: float) -> str:
    """Interpret BMI category."""
    if bmi < 18.5:
        return "underweight"
    elif bmi < 25:
        return "normal weight"
    elif bmi < 30:
        return "overweight"
    else:
        return "obese"

def interpret_salt_intake(salt: float) -> Tuple[str, str]:
    """Interpret daily salt intake."""
    if salt < 5:
        return "low", "well below recommended limits"
    elif salt < 6:
        return "adequate", "within recommended limits (WHO <5g/day)"
    elif salt < 10:
        return "moderate", "above recommended limits"
    else:
        return "high", "significantly exceeding recommended limits"

def interpret_stress(stress: int) -> str:
    """Interpret stress score (1-10)."""
    if stress <= 3:
        return "low"
    elif stress <= 6:
        return "moderate"
    else:
        return "high"

def get_age_group(age: int) -> str:
    """Categorize age into groups."""
    if age < 18:
        return "pediatric"
    elif age < 40:
        return "young adult"
    elif age < 60:
        return "middle-aged"
    else:
        return "older adult"

# -----------------------------
# Case Study Generation
# -----------------------------
def generate_hypertension_narrative(row: pd.Series, case_id: str) -> Dict:
    """
    Generate a clinical case narrative from hypertension dataset.
    
    Returns a dictionary with:
        - case_id
        - narrative (full text)
        - category
        - metadata
    """
    # Extract data
    age = int(row['Age']) if not pd.isna(row['Age']) else 0
    salt_intake = float(row['Salt_Intake']) if not pd.isna(row['Salt_Intake']) else 0
    stress_score = int(row['Stress_Score']) if not pd.isna(row['Stress_Score']) else 0
    bp_history = row['BP_History']
    sleep_duration = float(row['Sleep_Duration'])
    bmi = float(row['BMI'])
    medication = row['Medication']
    family_history = row['Family_History']
    exercise_level = row['Exercise_Level']
    smoking_status = row['Smoking_Status']
    has_htn = row['Has_Hypertension']
    
    # Interpretations
    bmi_category = interpret_bmi(bmi)
    salt_cat, salt_interp = interpret_salt_intake(salt_intake)
    stress_level = interpret_stress(stress_score)
    age_group = get_age_group(age)
    
    # Determine case category
    if has_htn == "Yes":
        if medication == "Yes":
            category = "Treated Hypertension"
        else:
            category = "Untreated Hypertension"
    else:
        if bp_history == "Yes" or salt_cat == "high" or stress_level == "high":
            category = "At-Risk for Hypertension"
        else:
            category = "Normal Blood Pressure"
    
    # Build narrative sections
    
    # 1. Demographics and presentation
    presentation = f"A {age}-year-old patient presented for blood pressure evaluation. "
    
    # 2. Medical history
    history_parts = []
    if bp_history == "Yes":
        history_parts.append("previous episodes of elevated blood pressure")
    if family_history == "Yes":
        history_parts.append("family history of hypertension")
    
    if history_parts:
        history = f"The patient has {' and '.join(history_parts)}. "
    else:
        history = "The patient has no significant personal or family history of hypertension. "
    
    # 3. Current medications
    if medication == "Yes" and has_htn == "Yes":
        meds = "The patient is currently on antihypertensive medication. "
    else:
        meds = "The patient is not currently taking antihypertensive medications. "
    
    # 4. Lifestyle factors
    exercise_text = {
        'Sedentary': 'reports a sedentary lifestyle with minimal physical activity',
        'Lightly Active': 'engages in light physical activity occasionally',
        'Moderately Active': 'maintains moderate regular physical activity',
        'Very Active': 'maintains a very active exercise regimen'
    }
    
    lifestyle_parts = []
    lifestyle_parts.append(exercise_text.get(exercise_level, 'has variable physical activity levels'))
    
    if smoking_status == "Smoker":
        lifestyle_parts.append("is an active smoker")
    elif smoking_status == "Former Smoker":
        lifestyle_parts.append("is a former smoker")
    else:
        lifestyle_parts.append("has never smoked")
    
    lifestyle_parts.append(f"sleeps approximately {sleep_duration:.1f} hours per night")
    
    lifestyle = f"The patient {', '.join(lifestyle_parts)}. "
    
    # 5. Dietary assessment
    dietary = f"Dietary assessment revealed an average daily salt intake of {salt_intake:.1f} g/day ({salt_interp}). "
    
    # 6. Physical examination
    physical = f"Physical examination showed a BMI of {bmi:.2f} kg/m² ({bmi_category}). "
    
    # 7. Psychosocial factors
    psychosocial = f"The patient reported a stress level of {stress_score}/10 ({stress_level} stress). "
    
    # 8. Assessment
    if has_htn == "Yes":
        if medication == "Yes":
            assessment = ("The patient has diagnosed hypertension currently managed with medication. "
                         "Continued monitoring and lifestyle modifications are recommended. ")
        else:
            assessment = ("The patient has hypertension that is not currently being treated pharmacologically. "
                         "Lifestyle interventions and possible medication initiation should be considered. ")
    elif bp_history == "Yes":
        assessment = ("While not currently hypertensive, the patient's history of elevated blood pressure "
                     "indicates increased cardiovascular risk. Preventive measures are recommended. ")
    else:
        assessment = "Blood pressure is currently within normal limits. "
    
    # 9. Clinical significance / teaching points
    teaching_points = []
    
    if salt_cat in ["moderate", "high"]:
        teaching_points.append("Dietary sodium reduction to <2.3g/day (ideally <1.5g/day) is a key "
                              "lifestyle intervention per ACC/AHA guidelines.")
    
    if stress_level == "high":
        teaching_points.append("Chronic stress contributes to hypertension development and poor blood pressure "
                              "control. Stress management techniques should be incorporated.")
    
    if sleep_duration < 6 or sleep_duration > 9:
        teaching_points.append("Both insufficient sleep (<6 hours) and excessive sleep (>9 hours) are "
                              "associated with increased cardiovascular risk.")
    
    if exercise_level == "Sedentary" and (has_htn == "Yes" or bp_history == "Yes"):
        teaching_points.append("Regular aerobic exercise (150 minutes/week of moderate intensity) can reduce "
                              "systolic blood pressure by 5-8 mmHg.")
    
    if bmi_category == "obese" and has_htn == "Yes":
        teaching_points.append("Weight reduction of even 5-10% can significantly improve blood pressure control "
                              "in overweight/obese patients with hypertension.")
    
    significance = " ".join(teaching_points) if teaching_points else ""
    
    # Combine all sections
    narrative_parts = [
        f"Case ID: {case_id}",
        f"Category: {category}",
        "",
        "Clinical Presentation:",
        presentation + history + meds,
        "",
        "Lifestyle Assessment:",
        lifestyle,
        "",
        "Dietary Assessment:",
        dietary,
        "",
        "Physical Examination:",
        physical,
        "",
        "Psychosocial Factors:",
        psychosocial,
        "",
        "Assessment:",
        assessment
    ]
    
    if significance:
        narrative_parts.extend(["", "Clinical Significance:", significance])
    
    narrative = "\n".join(narrative_parts)
    
    # Metadata
    metadata = {
        'case_id': case_id,
        'category': category,
        'age': age,
        'age_group': age_group,
        'bmi': bmi,
        'bmi_category': bmi_category,
        'salt_intake': salt_intake,
        'salt_category': salt_cat,
        'stress_score': stress_score,
        'stress_level': stress_level,
        'sleep_duration': sleep_duration,
        'exercise_level': exercise_level,
        'smoking_status': smoking_status,
        'bp_history': bp_history,
        'family_history': family_history,
        'on_medication': medication,
        'has_hypertension': has_htn
    }
    
    return{
        'case_id': case_id,
        'narrative': narrative,
        'category': category,
        'metadata': metadata
    }

# -----------------------------
# Sampling Strategy
# -----------------------------
def stratified_sample(df: pd.DataFrame, n_samples: int) -> pd.DataFrame:
    """
    Perform stratified sampling to ensure diversity.
    """
    df = df.copy()
    df['age_group'] = df['Age'].apply(get_age_group)
    df['bmi_category'] = df['BMI'].apply(interpret_bmi)
    
    samples = []
    
    # Sample hypertensive cases
    htn = df[df['Has_Hypertension'] == "Yes"]
    n_htn = min(int(n_samples * 0.4), len(htn))
    if len(htn) > 0:
        samples.append(htn.sample(n=n_htn, random_state=42))
    
    # Sample at-risk cases
    at_risk = df[(df['Has_Hypertension'] == "No") & (df['BP_History'] == "Yes")]
    n_risk = min(int(n_samples * 0.3), len(at_risk))
    if len(at_risk) > 0:
        samples.append(at_risk.sample(n=n_risk, random_state=42))
    
    # Sample normal cases
    normal = df[(df['Has_Hypertension'] == "No") & (df['BP_History'] == "No")]
    n_normal = n_samples - sum(len(s) for s in samples)
    if len(normal) > 0 and n_normal > 0:
        samples.append(normal.sample(n=min(n_normal, len(normal)), random_state=42))
    
    result = pd.concat(samples, ignore_index=True)
    return result.sample(frac=1, random_state=42).reset_index(drop=True)

# -----------------------------
# Main
# -----------------------------
def main(csv_path: str, num_cases: int, output_dir: Path):
    """Generate clinical case studies from hypertension dataset."""
    print(f"Loading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows")
    
    print(f"\nSelecting {num_cases} diverse cases using stratified sampling...")
    sampled_df = stratified_sample(df, num_cases)
    print(f"Selected {len(sampled_df)} cases")
    
    # Show distribution
    print("\nSample distribution:")
    htn_count = (sampled_df['Has_Hypertension'] == "Yes").sum()
    print(f"  Hypertensive: {htn_count} ({htn_count/len(sampled_df)*100:.1f}%)")
    print(f"  Non-hypertensive: {len(sampled_df) - htn_count}")
    
    print(f"\nGenerating case narratives...")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    all_metadata = []
    
    for idx, row in sampled_df.iterrows():
        case_id = f"HTN_{2024}_{idx:04d}"
        case = generate_hypertension_narrative(row, case_id)
        
        # Save narrative to text file
        case_file = output_dir / f"{case_id}.txt"
        with case_file.open('w', encoding='utf-8') as f:
            f.write(case['narrative'])
        
        all_metadata.append(case['metadata'])
        
        if (idx + 1) % 100 == 0:
            print(f"  Generated {idx + 1}/{len(sampled_df)} cases...")
    
    # Save metadata
    metadata_file = output_dir / "case_metadata.json"
    with metadata_file.open('w', encoding='utf-8') as f:
        json.dump(all_metadata, f, indent=2, ensure_ascii=False)
    
    print(f"\nSuccessfully generated {len(sampled_df)} case studies!")
    print(f"Output directory: {output_dir.resolve()}")
    print(f"Metadata: {metadata_file.resolve()}")
    
    print("\nNext steps:")
    print("  python src/build_case_index.py --domain hypertension --case-dir data/processed/hypertension_cases")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate clinical case studies from hypertension dataset"
    )
    parser.add_argument(
        "--csv",
        default="data/raw/hypertension/tabular/hypertension_dataset.csv",
        help="Path to hypertension CSV dataset"
    )
    parser.add_argument(
        "--num-cases",
        type=int,
        default=DEFAULT_NUM_CASES,
        help=f"Number of case studies to generate (default: {DEFAULT_NUM_CASES})"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Output directory for case studies (default: {OUTPUT_DIR})"
    )
    
    args = parser.parse_args()
    main(args.csv, args.num_cases, args.output_dir)
