from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Any, Dict
from dataclasses import dataclass, field

Decision = Literal["ALLOW", "REDIRECT", "URGENT"]
Route = Literal["diabetes", "hypertension", "cholesterol", "none"]


class GatekeeperOut(BaseModel):
    decision: Decision
    reason: str
    topic_hint: Optional[
        Literal["diabetes", "hypertension", "cholesterol"]
    ] = None
    safety_note: str = ""


class CoordinatorOut(BaseModel):
    route_to: Route
    secondary_domain: Optional[Literal["diabetes", "hypertension", "cholesterol"]] = None
    why: List[str] = Field(default_factory=list)


class DiabetesLabs(BaseModel):
    hba1c_percent: Optional[float] = None
    fasting_glucose_mgdl: Optional[float] = None
    ogtt_2h_mgdl: Optional[float] = None
    random_glucose_mgdl: Optional[float] = None


class EvidenceChunk(BaseModel):
    text: str
    source: str = ""
    chunk_id: str = ""
    score: float = 0.0
    index_label: str = ""  # "cases" / "guidelines"
    org: str = ""
    published_date: str = ""
    title: str = ""
    url: str = ""


class DiabetesAgentOut(BaseModel):
    domain: Literal["diabetes"] = "diabetes"
    parsed_labs: DiabetesLabs = Field(default_factory=DiabetesLabs)
    parsed_symptoms: List[str] = Field(default_factory=list)
    screening_category: Literal[
        "normal_range",
        "prediabetes_range",
        "diabetes_range",
        "insufficient_data"
    ]
    reasons: List[str] = Field(default_factory=list)
    evidence: List[EvidenceChunk] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)
    questions_to_confirm: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=0.6)


@dataclass
class GatekeeperResult:
    decision: str = "DENY"
    topic_hint: Optional[str] = None
    reason: Optional[str] = None
    missing_info: Optional[Dict[str, Any]] = field(default_factory=dict)

@dataclass
class Route:
    route_to: Optional[str] = None
    details: Optional[Dict[str, Any]] = field(default_factory=dict)

@dataclass
class State:
    user_query: str
    gatekeeper: Optional[GatekeeperResult] = None
    route: Optional[Route] = None