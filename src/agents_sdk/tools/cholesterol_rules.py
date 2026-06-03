from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from agents import function_tool


class CholesterolRulesOut(BaseModel):
    category: Literal[
        "optimal",
        "borderline_high",
        "high",
        "very_high",
        "insufficient_data",
    ]
    reasons: List[str] = Field(default_factory=list)


@function_tool
def classify_lipid_panel(
    ldl_mgdl: Optional[float] = None,
    hdl_mgdl: Optional[float] = None,
    triglycerides_mgdl: Optional[float] = None,
    total_cholesterol_mgdl: Optional[float] = None,
) -> CholesterolRulesOut:
    """
    Deterministic lipid classification based on common clinical thresholds.

    CITATION: data/raw/cholesterol/AHA_ACC/AHAACC_CHOL_001.pdf
    - Page 14: "4.2. Severe Hypercholesterolemia (LDL-C >= 190 mg/dL)"
    - Page 3: "persistently elevated LDL-C levels >= 160 mg/dL"
    - Page 32: "hypertriglyceridemia (fasting triglycerides >= 500 mg/dL)"
    """

    def rank(cat: str) -> int:
        return {
            "insufficient_data": 0,
            "optimal": 1,
            "borderline_high": 2,
            "high": 3,
            "very_high": 4,
        }.get(cat, 0)

    category = "insufficient_data"
    reasons: List[str] = []

    # LDL classification
    if isinstance(ldl_mgdl, (int, float)):
        ldl = float(ldl_mgdl)

        if ldl >= 190:
            category = "very_high"
            reasons.append(f"LDL {ldl} mg/dL is very high (≥190).")
        elif 160 <= ldl <= 189:
            if rank("high") > rank(category):
                category = "high"
            reasons.append(f"LDL {ldl} mg/dL is high (160–189).")
        elif 130 <= ldl <= 159:
            if rank("borderline_high") > rank(category):
                category = "borderline_high"
            reasons.append(f"LDL {ldl} mg/dL is borderline high (130–159).")
        else:
            if rank("optimal") > rank(category):
                category = "optimal"
            reasons.append(f"LDL {ldl} mg/dL is optimal (<130).")

    # HDL (protective)
    if isinstance(hdl_mgdl, (int, float)):
        hdl = float(hdl_mgdl)
        if hdl < 40:
            reasons.append(f"HDL {hdl} mg/dL is low (increased cardiovascular risk).")
        elif hdl >= 60:
            reasons.append(f"HDL {hdl} mg/dL is protective (≥60).")

    # Triglycerides
    if isinstance(triglycerides_mgdl, (int, float)):
        tg = float(triglycerides_mgdl)
        if tg >= 500:
            reasons.append(f"Triglycerides {tg} mg/dL are very high (≥500).")
        elif 200 <= tg <= 499:
            reasons.append(f"Triglycerides {tg} mg/dL are high (200–499).")
        elif 150 <= tg <= 199:
            reasons.append(f"Triglycerides {tg} mg/dL are borderline high (150–199).")

    if category == "insufficient_data" and not reasons:
        reasons.append("No interpretable lipid values found in the message.")

    return CholesterolRulesOut(category=category, reasons=reasons)
