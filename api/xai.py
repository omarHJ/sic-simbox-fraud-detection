import math

import pandas as pd

from src.evaluation.explainability import (
    build_sim_explanation,
    explain_xgboost,
)

"""Helpers for integrating verified SHAP evidence into the API."""

from src.evaluation.case_summary import (
    build_evidence,
    validate_explanation,
)

def explain_xgboost_alert(
    bundle,
    features,
    training_background,
    sim_id,
    threshold,
    expected_score,
):
    """Generate and verify a real XGBoost alert explanation."""

    feature_cols = list(bundle["feature_cols"])

    # Preserve the exact feature order used during training.
    X_explain = pd.DataFrame([features])[feature_cols].astype(float)
    X_background = training_background[feature_cols].copy()

    # The SHAP background must contain training observations only.
    explanation, probabilities = explain_xgboost(
        bundle["pipeline"],
        X_background,
        X_explain,
    )

    # Verify that we are explaining the same score returned by the API.
    score = float(probabilities[0])

    if not math.isclose(
        score,
        float(expected_score),
        rel_tol=1e-4,
        abs_tol=1e-5,
    ):
        raise ValueError(
            "SHAP explanation score differs from API prediction."
        )

    structured = build_sim_explanation(
        explanation,
        probabilities,
        row_index=0,
        sim_id=sim_id,
        threshold=threshold,
        model_name="XGBoost",
    )

    return {
        "explanation": structured,
        "reasons": top_shap_reasons(structured),
    }

def top_shap_reasons(explanation: dict, limit: int = 3) -> list[str]:
    """Return the strongest verified risk-increasing SHAP reasons."""

    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer.")

    # Verify that SHAP contributions reconstruct the prediction.
    validated = validate_explanation(explanation)

    # Convert contributions into human-readable evidence.
    evidence = build_evidence(validated)

    # Only return factors that increased the fraud score.
    positive = [
        item for item in evidence
        if item["shap_value"] > 0
    ]

    positive.sort(
        key=lambda item: item["shap_value"],
        reverse=True,
    )

    return [
        item["sentence"]
        for item in positive[:limit]
    ]