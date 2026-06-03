from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from agents import function_tool


class DiabetesRulesOut(BaseModel):
    category: Literal["normal_range", "prediabetes_range", "diabetes_range", "insufficient_data"]
    reasons: List[str] = Field(default_factory=list)


@function_tool
def classify_diabetes_labs(
    hba1c_percent: Optional[float] = None,
    fasting_glucose_mgdl: Optional[float] = None,
    ogtt_2h_mgdl: Optional[float] = None,
    random_glucose_mgdl: Optional[float] = None,
) -> DiabetesRulesOut:
    """
    Deterministic diabetes screening classification.

    CITATION: data/raw/diabetes/ADA/ADA_DIA_001.pdf 
    - Page 2: "Criteria for the diagnosis of diabetes... A1C >= 6.5%"
    - Page 2: "OR FPG >= 126 mg/dL... Fasting is defined as no caloric intake for at least 8 h"
    - Page 2: "random plasma glucose >= 200 mg/dL"
    
    Inputs are optional because the user may provide only some values.
    Output is a strict, structured object (category + reasons) to prevent hallucination.
    """

    def rank(cat: str) -> int:
        return {
            "insufficient_data": 0,
            "normal_range": 1,
            "prediabetes_range": 2,
            "diabetes_range": 3,
        }.get(cat, 0)

    category: str = "insufficient_data"
    reasons: List[str] = []

    # HbA1c thresholds (%)
    if isinstance(hba1c_percent, (int, float)):
        a1c = float(hba1c_percent)
        if a1c >= 6.5:
            category = "diabetes_range"
            reasons.append(f"HbA1c {a1c}% is in the diabetes range (≥ 6.5%).")
        elif 5.7 <= a1c <= 6.4:
            if rank("prediabetes_range") > rank(category):
                category = "prediabetes_range"
            reasons.append(f"HbA1c {a1c}% is in the prediabetes range (5.7–6.4%).")
        else:
            if rank("normal_range") > rank(category):
                category = "normal_range"
            reasons.append(f"HbA1c {a1c}% is in the normal range (< 5.7%).")

    # Fasting plasma glucose thresholds (mg/dL)
    if isinstance(fasting_glucose_mgdl, (int, float)):
        fpg = float(fasting_glucose_mgdl)
        if fpg >= 126:
            category = "diabetes_range"
            reasons.append(f"Fasting glucose {fpg} mg/dL is in the diabetes range (≥ 126).")
        elif 100 <= fpg <= 125:
            if rank("prediabetes_range") > rank(category):
                category = "prediabetes_range"
            reasons.append(f"Fasting glucose {fpg} mg/dL is in the prediabetes range (100–125).")
        else:
            if rank("normal_range") > rank(category):
                category = "normal_range"
            reasons.append(f"Fasting glucose {fpg} mg/dL is in the normal range (< 100).")

    # 2-hour OGTT thresholds (mg/dL)
    if isinstance(ogtt_2h_mgdl, (int, float)):
        ogtt = float(ogtt_2h_mgdl)
        if ogtt >= 200:
            category = "diabetes_range"
            reasons.append(f"2-hour OGTT {ogtt} mg/dL is in the diabetes range (≥ 200).")
        elif 140 <= ogtt <= 199:
            if rank("prediabetes_range") > rank(category):
                category = "prediabetes_range"
            reasons.append(f"2-hour OGTT {ogtt} mg/dL is in the prediabetes range (140–199).")
        else:
            if rank("normal_range") > rank(category):
                category = "normal_range"
            reasons.append(f"2-hour OGTT {ogtt} mg/dL is in the normal range (< 140).")

    # Random glucose (supportive only, without symptoms)
    if isinstance(random_glucose_mgdl, (int, float)):
        rnd = float(random_glucose_mgdl)
        if rnd >= 200:
            reasons.append(f"Random glucose {rnd} mg/dL is high (≥ 200); clinical context matters.")

    if category == "insufficient_data" and not reasons:
        reasons.append("No interpretable diabetes lab values were found in the message.")

    return DiabetesRulesOut(category=category, reasons=reasons)
