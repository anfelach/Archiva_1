# src/generate_case_studies.py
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
OUTPUT_DIR = Path("data/processed/diabetes_cases")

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

def interpret_hba1c(hba1c: float) -> Tuple[str, str]:
    """
    Interpret HbA1c level.
    Returns: (category, clinical_interpretation)
    """
    if hba1c < 5.7:
        return "normal", "within normal range"
    elif hba1c < 6.5:
        return "prediabetes", "indicative of prediabetes"
    else:
        return "diabetes", "meeting diagnostic criteria for diabetes (≥6.5%)"

def interpret_glucose(glucose: int) -> Tuple[str, str]:
    """
    Interpret fasting blood glucose.
    Returns: (category, clinical_interpretation)
    """
    if glucose < 100:
        return "normal", "within normal range"
    elif glucose < 126:
        return "prediabetes", "indicating impaired fasting glucose"
    else:
        return "diabetes", "meeting diagnostic criteria for diabetes (≥126 mg/dL)"

def get_age_group(age: float) -> str:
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
def generate_case_narrative(row: pd.Series, case_id: str) -> Dict:
    """
    Generate a clinical case narrative from a data row.
    
    Returns a dictionary with:
        - case_id
        - narrative (full text)
        - category
        - metadata
    """
    # Extract data
    gender = row['gender']
    age = int(row['age']) if not pd.isna(row['age']) else 0
    hypertension = int(row['hypertension'])
    heart_disease = int(row['heart_disease'])
    smoking = row['smoking_history']
    bmi = float(row['bmi'])
    hba1c = float(row['HbA1c_level'])
    glucose = int(row['blood_glucose_level'])
    has_diabetes = int(row['diabetes'])
    
    # Interpretations
    bmi_category = interpret_bmi(bmi)
    hba1c_cat, hba1c_interp = interpret_hba1c(hba1c)
    glucose_cat, glucose_interp = interpret_glucose(glucose)
    age_group = get_age_group(age)
    
    # Determine case category
    if has_diabetes:
        if hba1c >= 9.0 or glucose >= 250:
            category = "Poorly Controlled Diabetes"
        elif hba1c >= 7.0:
            category = "Suboptimally Controlled Diabetes"
        else:
            category = "Newly Diagnosed Type 2 Diabetes"
    else:
        if hba1c_cat == "prediabetes" or glucose_cat == "prediabetes":
            category = "Prediabetes - High Risk"
        else:
            category = "Normal Glucose Metabolism"
    
    # Build narrative sections
    
    # 1. Demographics and presentation
    gender_pronoun = "She" if gender == "Female" else "He" if gender == "Male" else "They"
    gender_possessive = "her" if gender == "Female" else "his" if gender == "Male" else "their"
    
    presentation = f"A {age}-year-old {gender.lower()} patient presented for evaluation. "
    
    # 2. Medical history
    history_parts = []
    if hypertension:
        history_parts.append("hypertension")
    if heart_disease:
        history_parts.append("heart disease")
    
    if history_parts:
        history = f"{gender_pronoun} has a documented history of {' and '.join(history_parts)}. "
    else:
        history = f"{gender_pronoun} has no significant past medical history. "
    
    # 3. Social history
    smoking_text = {
        'never': 'has never smoked',
        'former': 'is a former smoker',
        'current': 'is a current smoker',
        'not current': 'previously smoked but quit',
        'ever': 'has a history of smoking',
        'No Info': 'has an unknown smoking history'
    }
    social = f"The patient {smoking_text.get(smoking, 'has an unknown smoking history')}. "
    
    # 4. Physical examination
    physical = f"Physical examination revealed a BMI of {bmi:.2f} kg/m² ({bmi_category}). "
    
    # 5. Laboratory findings
    lab = f"Laboratory results showed an HbA1c level of {hba1c:.1f}% ({hba1c_interp}) and fasting blood glucose of {glucose} mg/dL ({glucose_interp}). "
    
    # 6. Assessment
    if has_diabetes:
        if hba1c >= 6.5 and glucose >= 126:
            assessment = (f"The combination of HbA1c ≥6.5% and fasting glucose ≥126 mg/dL meets "
                         f"American Diabetes Association (ADA) diagnostic criteria for Type 2 diabetes mellitus. ")
        elif hba1c >= 6.5:
            assessment = f"The HbA1c level of {hba1c:.1f}% meets ADA diagnostic criteria for diabetes. "
        else:
            assessment = f"Based on laboratory findings, the patient has Type 2 diabetes. "
    elif hba1c_cat == "prediabetes" or glucose_cat == "prediabetes":
        assessment = (f"The patient meets criteria for prediabetes, indicating increased risk for "
                     f"developing Type 2 diabetes. Lifestyle interventions are recommended. ")
    else:
        assessment = f"Laboratory findings are within normal limits, indicating normal glucose metabolism. "
    
    # 7. Clinical significance / teaching point
    teaching_points = []
    
    if has_diabetes and bmi < 25:
        teaching_points.append("This case illustrates that Type 2 diabetes can occur in normal-weight individuals, "
                              "emphasizing the importance of screening regardless of body habitus.")
    
    if has_diabetes and age < 40:
        teaching_points.append("Early-onset Type 2 diabetes in young adults is increasingly common and may require "
                              "more aggressive management to prevent long-term complications.")
    
    if (hypertension or heart_disease) and has_diabetes:
        teaching_points.append("The presence of cardiovascular comorbidities alongside diabetes necessitates "
                              "comprehensive cardiovascular risk management according to current guidelines.")
    
    if hba1c >= 9.0:
        teaching_points.append("Severely elevated HbA1c indicates poor glycemic control and increased risk of "
                              "both acute and chronic diabetic complications.")
    
    if not has_diabetes and (hba1c_cat == "prediabetes" or glucose_cat == "prediabetes"):
        teaching_points.append("Prediabetes represents a critical window for intervention through lifestyle "
                              "modifications to prevent or delay progression to Type 2 diabetes.")
    
    significance = " ".join(teaching_points) if teaching_points else ""
    
    # Combine all sections
    narrative_parts = [
        f"Case ID: {case_id}",
        f"Category: {category}",
        "",
        "Clinical Presentation:",
        presentation + history + social,
        "",
        "Physical Examination:",
        physical,
        "",
        "Laboratory Findings:",
        lab,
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
        'gender': gender,
        'bmi': bmi,
        'bmi_category': bmi_category,
        'hba1c': hba1c,
        'glucose': glucose,
        'has_diabetes': bool(has_diabetes),
        'hypertension': bool(hypertension),
        'heart_disease': bool(heart_disease),
        'smoking_history': smoking,
        'age_group': age_group
    }
    
    return {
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
    
    Strata:
    - Diabetes status (yes/no)
    - Age groups
    - BMI categories
    - HbA1c levels
    """
    # Add stratification columns
    df = df.copy()
    df['age_group'] = df['age'].apply(get_age_group)
    df['bmi_category'] = df['bmi'].apply(interpret_bmi)
    df['hba1c_category'] = df['HbA1c_level'].apply(lambda x: interpret_hba1c(x)[0])
    
    # Ensure we get diverse samples
    samples = []
    
    # 1. Sample diabetic cases (ensure good representation)
    diabetic = df[df['diabetes'] == 1]
    n_diabetic = min(int(n_samples * 0.4), len(diabetic))  # 40% diabetic cases
    samples.append(diabetic.sample(n=n_diabetic, random_state=42))
    
    # 2. Sample prediabetic cases
    prediabetic = df[(df['diabetes'] == 0) & 
                     ((df['hba1c_category'] == 'prediabetes') | 
                      (df['blood_glucose_level'] >= 100))]
    n_prediabetic = min(int(n_samples * 0.3), len(prediabetic))  # 30% prediabetic
    if len(prediabetic) > 0:
        samples.append(prediabetic.sample(n=n_prediabetic, random_state=42))
    
    # 3. Sample normal cases
    normal = df[(df['diabetes'] == 0) & 
                (df['hba1c_category'] == 'normal') & 
                (df['blood_glucose_level'] < 100)]
    n_normal = n_samples - sum(len(s) for s in samples)
    if len(normal) > 0 and n_normal > 0:
        samples.append(normal.sample(n=min(n_normal, len(normal)), random_state=42))
    
    result = pd.concat(samples, ignore_index=True)
    return result.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle

# -----------------------------
# Main
# -----------------------------
def main(csv_path: str, num_cases: int, output_dir: Path):
    """
    Generate clinical case studies from diabetes dataset.
    """
    print(f"Loading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows")
    
    print(f"\nSelecting {num_cases} diverse cases using stratified sampling...")
    sampled_df = stratified_sample(df, num_cases)
    print(f"Selected {len(sampled_df)} cases")
    
    # Show distribution
    print("\nSample distribution:")
    print(f"  Diabetic: {sampled_df['diabetes'].sum()} ({sampled_df['diabetes'].sum()/len(sampled_df)*100:.1f}%)")
    print(f"  Non-diabetic: {len(sampled_df) - sampled_df['diabetes'].sum()}")
    
    print(f"\nGenerating case narratives...")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    all_metadata = []
    
    for idx, row in sampled_df.iterrows():
        case_id = f"DM_{2024}_{idx:04d}"
        case = generate_case_narrative(row, case_id)
        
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
    print(f"Case files: {output_dir.resolve()}/*.txt")
    print(f"Metadata: {metadata_file.resolve()}")
    
    print("\nNext steps:")
    print("1. Review sample cases to ensure quality")
    print("2. Run build_csv_index.py to create embeddings from case studies")
    print(f"   Example: python src/build_case_index.py --domain diabetes")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate clinical case studies from diabetes dataset"
    )
    parser.add_argument(
        "--csv",
        default="data/raw/diabetes/tabular/diabetes_dataset.csv",
        help="Path to diabetes CSV dataset"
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
