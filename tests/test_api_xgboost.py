"""The API serves one XGBoost model per window, with its own threshold and SHAP reasons."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from api.main import app
from src.evaluation.case_summary import generate_case_summary, validate_explanation
from src.models.pipeline import save_checkpoint

xgb = pytest.importorskip("xgboost")

FEATURES = ["out_contacts", "callback_share", "unique_cells"]
THRESHOLDS = {1: 0.3, 24: 0.6}


def _train(seed):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "out_contacts": rng.integers(0, 60, 400).astype(float),
        "callback_share": rng.random(400),
        "unique_cells": rng.integers(1, 6, 400).astype(float),
    })
    X.loc[::17, "callback_share"] = np.nan                 # the imputer must handle gaps
    y = ((X["out_contacts"] > 35) & (X["callback_share"].fillna(0.5) < 0.4)).astype(int)
    model = Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("model", xgb.XGBClassifier(n_estimators=30, max_depth=3, random_state=seed))])
    return model.fit(X, y)


@pytest.fixture
def client(tmp_path, monkeypatch):
    for hours, cut in THRESHOLDS.items():
        save_checkpoint(_train(hours), FEATURES, path=tmp_path / f"xgboost_{hours}h.joblib",
                        metadata={"model_name": "xgboost", "window_hours": hours, "threshold": cut})
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.delenv("DEMO_MODEL", raising=False)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setattr("api.db._memory", [])
    with TestClient(app) as test_client:
        yield test_client


def _row(sim, hours, out_contacts, callback_share):
    return {"run_id": "r1", "sim_id": sim, "window_hours": hours,
            "features": {"out_contacts": out_contacts, "callback_share": callback_share, "unique_cells": 1}}


def test_health_lists_each_window_and_its_threshold(client):
    health = client.get("/health").json()
    assert health["model_loaded"] and health["windows"] == [1, 24]
    assert health["thresholds"] == {"1": 0.3, "24": 0.6}


def test_each_window_uses_its_own_model_and_threshold(client):
    rows = [_row("box1", 1, 55, 0.05), _row("box24", 24, 55, 0.05), _row("normal", 24, 3, 0.9)]
    predictions = client.post("/predict", json={"rows": rows}).json()["predictions"]
    assert [p["threshold"] for p in predictions] == [0.3, 0.6, 0.6]
    assert [p["is_alert"] for p in predictions] == [True, True, False]
    assert predictions[2]["explanation"] is None and predictions[2]["reasons"] == []


def test_alerts_carry_shap_values_that_rebuild_the_score(client):
    row = _row("box", 24, 55, 0.05)
    row["features"]["unique_cells"] = None                  # a gap the imputer fills
    prediction = client.post("/predict", json={"rows": [row]}).json()["predictions"][0]
    explanation = prediction["explanation"]
    validate_explanation(explanation)               # Hamzah's check: SHAP values add up to the score
    total = explanation["base_value"] + sum(c["shap_value"] for c in explanation["feature_contributions"])
    assert 1 / (1 + np.exp(-total)) == pytest.approx(prediction["score"], abs=1e-5)
    assert {c["feature"] for c in explanation["feature_contributions"]} == set(FEATURES)
    assert next(c for c in explanation["feature_contributions"] if c["feature"] == "unique_cells")["value"] is None
    assert prediction["reasons"] and prediction["reasons"][0].split(":")[0] in {
        "Distinct outgoing contacts", "Callback share", "Distinct cell towers"}
    assert "box" in generate_case_summary(explanation)["summary_text"]   # ready for the case summaries


def test_alert_list_keeps_the_reasons(client):
    client.post("/predict", json={"rows": [_row("box", 24, 55, 0.05)]})
    alert = client.get("/alerts").json()[0]
    assert alert["sim_id"] == "box" and alert["reasons"] and alert["explanation"]["flagged"]


def test_a_window_without_a_model_is_refused(client):
    response = client.post("/predict", json={"rows": [_row("s", 6, 55, 0.05)]})
    assert response.status_code == 422 and "6h" in response.text
