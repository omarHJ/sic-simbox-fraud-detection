"""Tests for multi-window XGBoost API routing."""

import pandas as pd
import pytest

from fastapi.testclient import TestClient

import api.main as api_main

from api import db


# =========================================================
# MODEL FIXTURES
# =========================================================

@pytest.fixture
def client(monkeypatch):

    monkeypatch.delenv(
        "DATABASE_URL",
        raising=False,
    )

    monkeypatch.setenv(
        "XGBOOST_MODEL_DIR",
        "mock_checkpoints",
    )

    monkeypatch.delenv(
        "DEMO_MODEL",
        raising=False,
    )

    db._memory.clear()

    thresholds = {
        1: 0.5,
        6: 0.3,
        24: 0.8,
    }

    registry = {
        hours: {
            "pipeline": object(),
            "feature_cols": ["out_contacts"],
            "metadata": {
                "model_name": "xgboost",
                "window_hours": hours,
                "threshold": threshold,
            },
        }
        for hours, threshold in thresholds.items()
    }

    monkeypatch.setattr(
        api_main,
        "load_xgboost_registry",
        lambda directory: registry,
    )

    monkeypatch.setattr(
        api_main,
        "load_xai_background",
        lambda bundle: pd.DataFrame({
            "out_contacts": [10.0, 20.0],
        }),
    )

    calls = []

    scores_by_window = {
        1: 0.55,
        6: 0.40,
        24: 0.70,
    }

    def fake_score(bundle, rows):

        hours = bundle["metadata"]["window_hours"]

        # All rows passed to this checkpoint must
        # belong to its observation window.
        assert all(
            row.window_hours == hours
            for row in rows
        )

        calls.append((hours, len(rows)))

        return (
            "xgboost",
            [
                scores_by_window[hours]
                for _ in rows
            ],
        )

    monkeypatch.setattr(
        api_main,
        "score",
        fake_score,
    )

    def fake_explain(
        bundle,
        features,
        training_background,
        sim_id,
        threshold,
        expected_score,
    ):

        hours = bundle["metadata"]["window_hours"]

        assert threshold == thresholds[hours]

        return {
            "explanation": {
                "sim_id": sim_id,
                "model_name": "XGBoost",
                "fraud_score": expected_score,
                "threshold": threshold,
                "window_hours": hours,
            },
            "reasons": [
                f"Verified SHAP reason for {hours}h model."
            ],
        }

    monkeypatch.setattr(
        api_main,
        "explain_xgboost_alert",
        fake_explain,
    )

    with TestClient(api_main.app) as test_client:
        yield test_client, calls

    db._memory.clear()


# =========================================================
# HELPER
# =========================================================

def row(sim_id, hours):

    return {
        "run_id": "MULTIWINDOW_TEST",
        "sim_id": sim_id,
        "window_hours": hours,
        "observation_day": 1,
        "features": {
            "out_contacts": 45.0,
        },
    }


# =========================================================
# ROUTING AND THRESHOLDS
# =========================================================

def test_mixed_windows_use_correct_models(client):

    test_client, calls = client

    response = test_client.post(
        "/predict",
        json={
            "rows": [
                row("SIM_24H", 24),
                row("SIM_6H_A", 6),
                row("SIM_1H", 1),
                row("SIM_6H_B", 6),
            ]
        },
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["model_name"] == "xgboost"

    predictions = data["predictions"]

    # Original request order must be preserved.
    assert [
        item["sim_id"]
        for item in predictions
    ] == [
        "SIM_24H",
        "SIM_6H_A",
        "SIM_1H",
        "SIM_6H_B",
    ]

    # Different thresholds produce different outcomes.
    assert [
        item["is_alert"]
        for item in predictions
    ] == [
        False,  # 0.70 < 24h threshold 0.80
        True,   # 0.40 >= 6h threshold 0.30
        True,   # 0.55 >= 1h threshold 0.50
        True,   # 0.40 >= 6h threshold 0.30
    ]

    # The API batches rows by window.
    assert calls == [
        (1, 1),
        (6, 2),
        (24, 1),
    ]

    # No explanation for a non-alert.
    assert predictions[0]["reasons"] == []

    # Correct reasons from each model.
    assert predictions[1]["reasons"] == [
        "Verified SHAP reason for 6h model."
    ]

    assert predictions[2]["reasons"] == [
        "Verified SHAP reason for 1h model."
    ]


# =========================================================
# SAVED SHAP EXPLANATIONS
# =========================================================

def test_multiwindow_alerts_preserve_explanations(client):

    test_client, _ = client

    response = test_client.post(
        "/predict",
        json={
            "rows": [
                row("SIM_ONE", 1),
                row("SIM_SIX", 6),
            ]
        },
    )

    assert response.status_code == 200

    alerts = test_client.get(
        "/alerts"
    ).json()

    assert len(alerts) == 2

    by_sim = {
        alert["sim_id"]: alert
        for alert in alerts
    }

    assert by_sim["SIM_ONE"]["reasons"] == [
        "Verified SHAP reason for 1h model."
    ]

    assert by_sim["SIM_SIX"]["reasons"] == [
        "Verified SHAP reason for 6h model."
    ]

    assert (
        by_sim["SIM_ONE"]["explanation"]["window_hours"]
        == 1
    )

    assert (
        by_sim["SIM_SIX"]["explanation"]["window_hours"]
        == 6
    )

    assert (
        by_sim["SIM_ONE"]["explanation"]["run_id"]
        == "MULTIWINDOW_TEST"
    )


# =========================================================
# HEALTH CHECK
# =========================================================

def test_health_reports_multiwindow_models_loaded(client):

    test_client, _ = client

    response = test_client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
    }