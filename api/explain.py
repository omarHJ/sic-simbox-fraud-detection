"""SHAP explanations for the alerts the API raises.

XGBoost computes exact tree SHAP values itself (pred_contribs), so the API needs no
training data as a SHAP background. The output uses the same format as
src/evaluation/explainability.py, so case_summary.py can turn it into a case summary.
"""
import math

import numpy as np
import pandas as pd

from src.evaluation.case_summary import FEATURE_LABELS, format_feature_value

TOP_REASONS = 3


def can_explain(pipeline) -> bool:
    return hasattr(pipeline[-1], "get_booster")


def explain(pipeline, X: pd.DataFrame, scores, threshold: float, model_name: str, ids: list[dict]) -> list[dict]:
    """Return one explanation per row of X. Values are in log-odds, like explainability.py."""
    import xgboost as xgb

    model = pipeline[-1]
    prepared = pipeline[:-1].transform(X) if len(pipeline) > 1 else X
    booster = model.get_booster()
    matrix = xgb.DMatrix(np.asarray(prepared, dtype=float), feature_names=booster.feature_names)
    contributions = booster.predict(matrix, pred_contribs=True)   # last column is the base value

    out = []
    for i, ident in enumerate(ids):
        items = []
        for feature, value, shap_value in zip(X.columns, X.iloc[i], contributions[i, :-1]):
            value = None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)
            shap_value = float(shap_value)
            direction = "increases_risk" if shap_value > 0 else "decreases_risk" if shap_value < 0 else "neutral"
            items.append({"feature": feature, "value": value, "shap_value": shap_value, "direction": direction})
        items.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
        score = float(scores[i])
        out.append({
            "sim_id": str(ident["sim_id"]),
            "run_id": str(ident["run_id"]),
            "window_hours": int(ident["window_hours"]),
            "model_name": model_name,
            "fraud_score": score,
            "threshold": float(threshold),
            "flagged": bool(score >= threshold),
            "base_value": float(contributions[i, -1]),
            "shap_unit": "log_odds",
            "feature_contributions": items,
        })
    return out


def reasons(explanation) -> list[str]:
    """The features that raised the score most, in plain words, e.g. 'Distinct outgoing contacts: 45'."""
    if not explanation:
        return []
    raised = [item for item in explanation["feature_contributions"] if item["shap_value"] > 0]
    return [
        f"{FEATURE_LABELS.get(item['feature'], item['feature']).capitalize()}: "
        f"{format_feature_value(item['feature'], item['value'])}"
        for item in raised[:TOP_REASONS]
    ]
