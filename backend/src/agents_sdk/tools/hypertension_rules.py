from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from agents import function_tool


class HypertensionRulesOut(BaseModel):
    category: Literal[
        "normal_range",
        "elevated",
        "stage_1_hypertension",
        "stage_2_hypertension",
        "hypertensive_crisis",
        "insufficient_data",
    ]
    reasons: List[str] = Field(default_factory=list)


@function_tool
def classify_blood_pressure(
    systolic_mmHg: Optional[float] = None,
    diastolic_mmHg: Optional[float] = None,
) -> HypertensionRulesOut:
    """
    Deterministic blood pressure classification based on ACC/AHA guidelines.
    
    CITATION: data/raw/hypertension/AHA/AHA_HTN_002.pdf
    - Page 102: "an SBP of 140 mm Hg or higher or a DBP of 90 mm Hg" (Stage 2)
    - Page 101: "an average SBP 130 mm Hg or higher" (Stage 1)
    """

    def rank(cat: str) -> int:
        return {
            "insufficient_data": 0,
            "normal_range": 1,
            "elevated": 2,
            "stage_1_hypertension": 3,
            "stage_2_hypertension": 4,
            "hypertensive_crisis": 5,
        }.get(cat, 0)

    category = "insufficient_data"
    reasons: List[str] = []

    if not isinstance(systolic_mmHg, (int, float)) and not isinstance(diastolic_mmHg, (int, float)):
        return HypertensionRulesOut(
            category="insufficient_data",
            reasons=["No interpretable blood pressure values found in the message."]
        )

    sys = float(systolic_mmHg) if isinstance(systolic_mmHg, (int, float)) else None
    dia = float(diastolic_mmHg) if isinstance(diastolic_mmHg, (int, float)) else None

    # Hypertensive crisis
    if (sys and sys >= 180) or (dia and dia >= 120):
        category = "hypertensive_crisis"
        reasons.append("Blood pressure is ≥180 systolic or ≥120 diastolic (hypertensive crisis).")

    # Stage 2
    if (sys and 140 <= sys < 180) or (dia and 90 <= dia < 120):
        if rank("stage_2_hypertension") > rank(category):
            category = "stage_2_hypertension"
        reasons.append("Blood pressure is in Stage 2 hypertension range (≥140 or ≥90).")

    # Stage 1
    if (sys and 130 <= sys <= 139) or (dia and 80 <= dia <= 89):
        if rank("stage_1_hypertension") > rank(category):
            category = "stage_1_hypertension"
        reasons.append("Blood pressure is in Stage 1 hypertension range (130–139 or 80–89).")

    # Elevated
    if sys and 120 <= sys <= 129 and (dia is None or dia < 80):
        if rank("elevated") > rank(category):
            category = "elevated"
        reasons.append("Systolic BP is 120–129 and diastolic <80 (elevated).")

    # Normal
    if (sys and sys < 120) and (dia and dia < 80):
        if rank("normal_range") > rank(category):
            category = "normal_range"
        reasons.append("Blood pressure is within normal range (<120/<80).")

    return HypertensionRulesOut(category=category, reasons=reasons)
