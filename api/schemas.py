"""Pydantic schemas for the Voyager API."""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class SimRow(BaseModel):
    run_id: str
    sim_id: str
    window_hours: Literal[1, 6, 24] = 24
    observation_day: int = 1
    features: dict[str, Optional[float]]


class PredictRequest(BaseModel):
    rows: list[SimRow] = Field(
        min_length=1,
        max_length=10000,
    )


class Prediction(BaseModel):
    run_id: str
    sim_id: str
    window_hours: int
    observation_day: int
    score: float
    is_alert: bool
    reasons: list[str] = []


class PredictResponse(BaseModel):
    model_name: str
    predictions: list[Prediction]


class StatusUpdate(BaseModel):
    status: Literal[
        "open",
        "confirmed",
        "dismissed",
    ]


# =========================================================
# CASE SUMMARY REQUESTS
# =========================================================

class SummaryGenerateRequest(BaseModel):
    """
    Request generation of a case summary.

    False: verified deterministic summary.
    True: attempt OpenRouter-assisted generation,
          with deterministic fallback on provider failure.
    """

    use_llm: bool = False


class SummaryReviewRequest(BaseModel):
    """
    Review the generated summary.

    This does NOT confirm or dismiss the fraud alert.
    """

    decision: Literal[
        "approved",
        "rejected",
    ]

    reviewer: str = Field(
        min_length=1,
        max_length=200,
    )

    notes: Optional[str] = None