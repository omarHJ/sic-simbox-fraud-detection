from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class SimRow(BaseModel):
    run_id: str
    sim_id: str
    window_hours: Literal[1, 6, 24] = 24
    observation_day: int = 1
    features: dict[str, Optional[float]]


class PredictRequest(BaseModel):
    rows: list[SimRow] = Field(min_length=1, max_length=10000)


class Prediction(BaseModel):
    run_id: str
    sim_id: str
    window_hours: int
    observation_day: int
    score: float
    threshold: float
    is_alert: bool
    reasons: list[str] = []
    explanation: Optional[dict[str, Any]] = None


class PredictResponse(BaseModel):
    model_name: str
    predictions: list[Prediction]


class StatusUpdate(BaseModel):
    status: Literal["open", "confirmed", "dismissed"]


# =========================================================
# CASE SUMMARY REQUESTS
# =========================================================

class SummaryGenerateRequest(BaseModel):
    use_llm: bool = False


class SummaryReviewRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    reviewer: str = Field(min_length=1, max_length=200)
    notes: Optional[str] = None