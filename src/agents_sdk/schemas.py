from pydantic import BaseModel, Field, field_validator, model_validator
from typing import List, Optional, Literal, Union
import json as _json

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
    org_full: str = ""
    published_date: str = ""
    title: str = ""
    url: str = ""
    page_start: Optional[int] = None
    page_end: Optional[int] = None


class DiabetesAgentOut(BaseModel):
    domain: Literal["diabetes"] = "diabetes"

    @model_validator(mode="before")
    @classmethod
    def strip_doubled_json(cls, v):
        """If the model outputs the same JSON object twice, keep only the first."""
        if isinstance(v, str):
            try:
                obj, _ = _json.JSONDecoder().raw_decode(v.strip())
                return obj
            except _json.JSONDecodeError:
                pass
        return v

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
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)

    @field_validator("confidence", mode="before")
    @classmethod
    def coerce_confidence(cls, v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.5
        return v / 100.0 if v > 1.0 else v

    @model_validator(mode="after")
    def recover_evidence_from_cache(self):
        """If the LLM left evidence=[], recover from the retrieve tool's cache."""
        if not self.evidence:
            try:
                import src.agents_sdk.tools.diabetes_retrieve as _mod
                cached = _mod._LAST_RESULTS
                if cached:
                    recovered = []
                    for chunk in cached:
                        if hasattr(chunk, "model_dump"):
                            recovered.append(chunk)
                        else:
                            recovered.append(EvidenceChunk(**{k: v for k, v in chunk.items() if k != "extra"}))
                    self.evidence = recovered
            except Exception:
                pass
        return self
