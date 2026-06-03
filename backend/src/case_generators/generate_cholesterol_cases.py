# src/generate_cholesterol_cases.py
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
OUTPUT_DIR = Path("data/processed/cholesterol_cases")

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

def interpret_ldl(ldl: float) -> Tuple[str, str]:
    """Interpret LDL cholesterol per ATP III/ACC/AHA guidelines."""
    if ldl < 70:
        return "optimal (very high-risk)", "optimal for very high cardiovascular risk patients"
    elif ldl < 100:
        return "optimal", "optimal level"
    elif ldl < 130:
        return "near optimal", "near optimal/above optimal"
    elif ldl < 160:
        return "borderline high", "borderline high"
    elif ldl < 190:
        return "high", "high"
    else:
        return "very high", "very high"

def interpret_hdl(hdl: float, sex: str) -> Tuple[str, str]:
    """Interpret HDL cholesterol (protective)."""
    if sex == "M":
        if hdl < 40:
            return "low", "low (increased CVD risk)"
        elif hdl >= 60:
            return "high (protective)", "high (cardioprotective)"
        else:
            return "normal", "within normal range"
    else:  # Female
        if hdl < 50:
            return "low", "low (increased CVD risk)"
        elif hdl >= 60:
            return "high (protective)", "high (cardioprotective)"
        else:
            return "normal", "within normal range"

def interpret_total_chol(total: float) -> Tuple[str, str]:
    """Interpret total cholesterol."""
    if total < 200:
        return "desirable", "desirable"
    elif total < 240:
        return "borderline high", "borderline high"
    else:
        return "high", "high"

def interpret_bp(systolic: float, diastolic: float) -> str:
    """Interpret blood pressure category per ACC/AHA 2017."""
    if systolic < 120 and diastolic < 80:
        return "normal"
    elif systolic < 130 and diastolic < 80:
        return "elevated"
    elif systolic < 140 or diastolic < 90:
        return "stage 1 hypertension"
    else:
        return "stage 2 hypertension"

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
def generate_cholesterol_narrative(row: pd.Series, case_id: str) -> Dict:
    """
    Generate a clinical case narrative from cholesterol/CVD risk dataset.
    
    Returns a dictionary with:
        - case_id
        - narrative (full text)
        - category
        - metadata
    """
    # Extract data
    sex = row['Sex']
    age = int(row['Age']) if not pd.isna(row['Age']) else 0
    bmi = float(row['BMI'])
    total_chol = float(row['Total Cholesterol (mg/dL)'])
    hdl = float(row['HDL (mg/dL)'])
    ldl = float(row['Estimated LDL (mg/dL)'])
    fbs = float(row['Fasting Blood Sugar (mg/dL)'])
    systolic = float(row['Systolic BP'])
    diastolic = float(row['Diastolic BP'])
    smoking = row['Smoking Status']
    diabetes = row['Diabetes Status']
    physical_activity = row['Physical Activity Level']
    family_history = row['Family History of CVD']
    cvd_risk_level = row['CVD Risk Level']
    cvd_risk_score = float(row['CVD Risk Score'])
    
    # Interpretations
    bmi_category = interpret_bmi(bmi)
    ldl_cat, ldl_interp = interpret_ldl(ldl)
    hdl_cat, hdl_interp = interpret_hdl(hdl, sex)
    total_cat, total_interp = interpret_total_chol(total_chol)
    bp_category = interpret_bp(systolic, diastolic)
    age_group = get_age_group(age)
    
    # Determine case category
    if ldl >= 190:
        category = "Severe Dyslipidemia"
    elif ldl >= 160:
        category = "High LDL Cholesterol"
    elif ldl >= 130 and (diabetes == "Diabetic" or cvd_risk_level == "High"):
        category = "Elevated LDL with High CVD Risk"
    elif ldl >= 100 and ldl < 130:
        category = "Borderline LDL - Risk Assessment Needed"
    elif (sex == "M" and hdl < 40) or (sex == "F" and hdl < 50):
        category = "Low HDL Cholesterol"
    else:
        category = "Optimal Lipid Profile"
    
    # Adjust category based on risk
    if cvd_risk_level == "High" and "Optimal" in category:
        category = "High CVD Risk Despite Optimal Lipids"
    
    # Build narrative sections
    
    # 1. Demographics and presentation
    gender_text = "male" if sex == "M" else "female"
    presentation = f"A {age}-year-old {gender_text} patient presented for cardiovascular risk assessment. "
    
    # 2. Medical and family history
    history_parts = []
    if diabetes == "Diabetic":
        history_parts.append("type 2 diabetes mellitus")
    if family_history == "Yes":
        history_parts.append("family history of cardiovascular disease")
    
    if history_parts:
        history = f"The patient has {' and '.join(history_parts)}. "
    else:
        history = "The patient has no significant personal or family history of cardiovascular disease. "
    
    # 3. Lifestyle factors
    activity_text = {
        'Sedentary': 'reports a sedentary lifestyle',
        'Light': 'engages in light physical activity',
        'Moderate': 'maintains moderate regular physical activity',
        'Vigorous': 'maintains vigorous regular exercise'
    }
    
    lifestyle_parts = []
    lifestyle_parts.append(activity_text.get(physical_activity, 'has variable physical activity'))
    
    if smoking == "Current Smoker":
        lifestyle_parts.append("is currently smoking")
    elif smoking == "Former Smoker":
        lifestyle_parts.append("is a former smoker")
    else:
        lifestyle_parts.append("has never smoked")
    
    lifestyle = f"The patient {' and '.join(lifestyle_parts)}. "
    
    # 4. Physical examination
    physical = f"Physical examination revealed a BMI of {bmi:.2f} kg/m² ({bmi_category}), blood pressure {systolic:.0f}/{diastolic:.0f} mmHg ({bp_category}). "
    
    # 5. Laboratory findings
    lab = (f"Lipid panel showed total cholesterol {total_chol:.0f} mg/dL ({total_interp}), "
           f"LDL cholesterol {ldl:.0f} mg/dL ({ldl_interp}), HDL cholesterol {hdl:.0f} mg/dL ({hdl_interp}). "
           f"Fasting blood glucose was {fbs:.0f} mg/dL. ")
    
    # 6. Risk assessment
    risk_assessment = (f"Cardiovascular risk assessment yielded a risk score of {cvd_risk_score:.2f}, "
                      f"categorized as {cvd_risk_level} risk per ACC/AHA guidelines. ")
    
    # 7. Clinical assessment
    if ldl >= 190:
        assessment = ("The LDL cholesterol ≥190 mg/dL meets criteria for severe hypercholesterolemia. "
                     "High-intensity statin therapy is recommended per ACC/AHA guidelines regardless of risk score. ")
    elif ldl >= 160 and (diabetes == "Diabetic" or cvd_risk_level == "High"):
        assessment = ("Elevated LDL cholesterol in the context of diabetes/high CVD risk warrants "
                     "lipid-lowering therapy. Statin therapy with potential addition of ezetimibe should be considered. ")
    elif diabetes == "Diabetic" and ldl >= 70:
        assessment = ("For patients with diabetes aged 40-75, moderate-to-high intensity statin therapy "
                     "is recommended per ACC/AHA guidelines, with LDL goal <70 mg/dL for high-risk patients. ")
    elif cvd_risk_level == "High":
        assessment = (f"The patient's 10-year ASCVD risk score ({cvd_risk_score:.1f}%) indicates high cardiovascular risk. "
                     "Statin therapy initiation should be discussed alongside lifestyle modifications. ")
    elif hdl_cat == "low":
        assessment = ("Low HDL cholesterol represents an independent cardiovascular risk factor. "
                     "Therapeutic lifestyle changes including aerobic exercise and smoking cessation "
                     "(if applicable) can raise HDL levels. ")
    else:
        assessment = "Lipid profile is currently within acceptable ranges. Continued lifestyle optimization recommended. "
    
    # 8. Clinical significance / teaching points
    teaching_points = []
    
    if ldl >= 190:
        teaching_points.append("Primary hypercholesterolemia with LDL ≥190 mg/dL may indicate familial hypercholesterolemia, "
                              "which requires family cascade screening and aggressive lipid management.")
    
    if diabetes == "Diabetic":
        teaching_points.append("Diabetes is considered an ASCVD risk equivalent. All diabetic patients aged 40-75 years "
                              "benefit from statin therapy per ACC/AHA guidelines.")
    
    if hdl < 40 and sex == "M" or (hdl < 50 and sex == "F"):
        teaching_points.append("Low HDL cholesterol (<40 mg/dL men, <50 mg/dL women) is an independent risk factor "
                              "and may indicate metabolic syndrome when combined with other risk factors.")
    
    if bp_category in ["stage 1 hypertension", "stage 2 hypertension"]:
        teaching_points.append("Concurrent hypertension and dyslipidemia amplify cardiovascular risk and require "
                              "comprehensive management of both conditions.")
    
    if bmi_category == "obese" and (ldl >= 130 or hdl_cat == "low"):
        teaching_points.append("Weight reduction of 5-10% can improve lipid profiles, with increases in HDL and "
                              "decreases in triglycerides and LDL cholesterol.")
    
    if smoking == "Current Smoker":
        teaching_points.append("Smoking cessation is one of the most effective interventions for cardiovascular "
                              "risk reduction, with benefits beginning within weeks of quitting.")
    
    significance = " ".join(teaching_points) if teaching_points else ""
    
    # Combine all sections
    narrative_parts = [
        f"Case ID: {case_id}",
        f"Category: {category}",
        "",
        "Clinical Presentation:",
        presentation + history,
        "",
        "Lifestyle Assessment:",
        lifestyle,
        "",
        "Physical Examination:",
        physical,
        "",
        "Laboratory Findings:",
        lab,
        "",
        "Cardiovascular Risk Assessment:",
        risk_assessment,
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
        'sex': sex,
        'age_group': age_group,
        'bmi': bmi,
        'bmi_category': bmi_category,
        'total_cholesterol': total_chol,
        'total_chol_category': total_cat,
        'ldl': ldl,
        'ldl_category': ldl_cat,
        'hdl': hdl,
        'hdl_category': hdl_cat,
        'fasting_blood_sugar': fbs,
        'systolic_bp': systolic,
        'diastolic_bp': diastolic,
        'bp_category': bp_category,
        'smoking_status': smoking,
        'diabetes_status': diabetes,
        'physical_activity': physical_activity,
        'family_history_cvd': family_history,
        'cvd_risk_level': cvd_risk_level,
        'cvd_risk_score': cvd_risk_score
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
    """
    df = df.copy()
    df['age_group'] = df['Age'].apply(get_age_group)
    df['bmi_category'] = df['BMI'].apply(interpret_bmi)
    df['ldl_category'] = df['Estimated LDL (mg/dL)'].apply(lambda x: interpret_ldl(x)[0])
    
    samples = []
    
    # Sample severe dyslipidemia (LDL ≥190)
    severe = df[df['Estimated LDL (mg/dL)'] >= 190]
    n_severe = min(int(n_samples * 0.15), len(severe))
    if len(severe) > 0:
        samples.append(severe.sample(n=n_severe, random_state=42))
    
    # Sample high LDL (160-189)
    high = df[(df['Estimated LDL (mg/dL)'] >= 160) & (df['Estimated LDL (mg/dL)'] < 190)]
    n_high = min(int(n_samples * 0.25), len(high))
    if len(high) > 0:
        samples.append(high.sample(n=n_high, random_state=42))
    
    # Sample borderline LDL (130-159)
    borderline = df[(df['Estimated LDL (mg/dL)'] >= 130) & (df['Estimated LDL (mg/dL)'] < 160)]
    n_borderline = min(int(n_samples * 0.3), len(borderline))
    if len(borderline) > 0:
        samples.append(borderline.sample(n=n_borderline, random_state=42))
    
    # Sample optimal/normal
    optimal = df[df['Estimated LDL (mg/dL)'] < 130]
    n_optimal = n_samples - sum(len(s) for s in samples)
    if len(optimal) > 0 and n_optimal > 0:
        samples.append(optimal.sample(n=min(n_optimal, len(optimal)), random_state=42))
    
    result = pd.concat(samples, ignore_index=True)
    return result.sample(frac=1, random_state=42).reset_index(drop=True)

# -----------------------------
# Main
# -----------------------------
def main(csv_path: str, num_cases: int, output_dir: Path):
    """Generate clinical case studies from cholesterol/CVD risk dataset."""
    print(f"Loading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows")
    
    print(f"\nSelecting {num_cases} diverse cases using stratified sampling...")
    sampled_df = stratified_sample(df, num_cases)
    print(f"Selected {len(sampled_df)} cases")
    
    # Show distribution
    print("\nSample LDL distribution:")
    severe = (sampled_df['Estimated LDL (mg/dL)'] >= 190).sum()
    high = ((sampled_df['Estimated LDL (mg/dL)'] >= 160) & (sampled_df['Estimated LDL (mg/dL)'] < 190)).sum()
    borderline = ((sampled_df['Estimated LDL (mg/dL)'] >= 130) & (sampled_df['Estimated LDL (mg/dL)'] < 160)).sum()
    optimal = (sampled_df['Estimated LDL (mg/dL)'] < 130).sum()
    print(f"  LDL >=190 (severe): {severe}")
    print(f"  LDL 160-189 (high): {high}")
    print(f"  LDL 130-159 (borderline): {borderline}")
    print(f"  LDL <130 (optimal/near-optimal): {optimal}")
    
    print(f"\nGenerating case narratives...")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    all_metadata = []
    
    for idx, row in sampled_df.iterrows():
        case_id = f"CHOL_{2024}_{idx:04d}"
        case = generate_cholesterol_narrative(row, case_id)
        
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
    print("  python src/build_case_index.py --domain cholesterol --case-dir data/processed/cholesterol_cases")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate clinical case studies from cholesterol/CVD risk dataset"
    )
    parser.add_argument(
        "--csv",
        default="data/raw/cholesterol/tabular/cholesterol_dataset.csv",
        help="Path to cholesterol CSV dataset"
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
