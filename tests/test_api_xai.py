import math

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

import api.main as api_main
import api.xai as xai

from api import db
from api.xai import top_shap_reasons


# =========================================================
# FICTIONAL SHAP FIXTURE
# =========================================================

def sample_explanation():

    log_odds = (
        -0.5
        + 1.2
        + 0.8
        - 0.3
    )

    probability = (
        1 / (1 + math.exp(-log_odds))
    )

    return {
        "sim_id": "SIM_TEST",
        "model_name": "XGBoost",
        "fraud_score": probability,
        "threshold": 0.4,
        "flagged": True,
        "base_value": -0.5,
        "shap_unit": "log_odds",
        "feature_contributions": [
            {
                "feature": "out_calls",
                "value": 40,
                "shap_value": 1.2,
                "direction": "increases_risk",
            },
            {
                "feature": "data_volume",
                "value": 250,
                "shap_value": 0.8,
                "direction": "increases_risk",
            },
            {
                "feature": "callback_share",
                "value": 0.1,
                "shap_value": -0.3,
                "direction": "decreases_risk",
            },
        ],
    }


# =========================================================
# REASONS TESTS
# =========================================================

def test_top_shap_reasons():

    reasons = top_shap_reasons(
        sample_explanation()
    )

    assert len(reasons) == 2

    assert (
        "outgoing call count"
        in reasons[0].lower()
    )

    assert (
        "internet data volume"
        in reasons[1].lower()
    )


def test_reason_limit():

    reasons = top_shap_reasons(
        sample_explanation(),
        limit=1,
    )

    assert len(reasons) == 1


def test_invalid_shap_evidence_rejected():

    explanation = sample_explanation()

    explanation["fraud_score"] = 0.1

    with pytest.raises(ValueError):

        top_shap_reasons(
            explanation
        )


# =========================================================
# XGBOOST SHAP ADAPTER TESTS
# =========================================================

def test_explain_xgboost_alert(monkeypatch):

    log_odds = (
        -0.5
        + 1.2
        + 0.8
        - 0.3
    )

    probability = (
        1 / (1 + math.exp(-log_odds))
    )

    features = {
        "out_calls": 40.0,
        "data_volume": 250.0,
        "callback_share": 0.1,
    }

    bundle = {
        "pipeline": object(),
        "feature_cols": list(features),
    }

    background = pd.DataFrame([
        {
            "out_calls": 10.0,
            "data_volume": 50.0,
            "callback_share": 0.5,
        }
    ])

    def fake_explain(
        pipeline,
        X_train,
        X_explain,
    ):

        assert pipeline is bundle["pipeline"]

        assert list(
            X_explain.columns
        ) == list(features)

        assert len(X_train) == 1

        explanation = SimpleNamespace(
            values=np.array([
                [1.2, 0.8, -0.3]
            ]),
            base_values=np.array([-0.5]),
            data=np.array([
                [40.0, 250.0, 0.1]
            ]),
            feature_names=list(features),
        )

        return (
            explanation,
            np.array([probability]),
        )

    monkeypatch.setattr(
        xai,
        "explain_xgboost",
        fake_explain,
    )

    result = xai.explain_xgboost_alert(
        bundle=bundle,
        features=features,
        training_background=background,
        sim_id="SIM_TEST",
        threshold=0.4,
        expected_score=probability,
    )

    assert (
        result["explanation"]["model_name"]
        == "XGBoost"
    )

    assert (
        result["explanation"]["flagged"]
        is True
    )

    assert len(
        result["reasons"]
    ) == 2


def test_explain_xgboost_rejects_score_mismatch(
    monkeypatch,
):

    def fake_explain(*args):

        explanation = SimpleNamespace(
            values=np.array([[1.0]]),
            base_values=np.array([0.0]),
            data=np.array([[10.0]]),
            feature_names=["out_calls"],
        )

        return (
            explanation,
            np.array([0.9]),
        )

    monkeypatch.setattr(
        xai,
        "explain_xgboost",
        fake_explain,
    )

    with pytest.raises(
        ValueError,
        match="differs",
    ):

        xai.explain_xgboost_alert(
            bundle={
                "pipeline": object(),
                "feature_cols": [
                    "out_calls"
                ],
            },
            features={
                "out_calls": 10.0,
            },
            training_background=pd.DataFrame({
                "out_calls": [5.0],
            }),
            sim_id="SIM_TEST",
            threshold=0.4,
            expected_score=0.2,
        )


# =========================================================
# API SHAP INTEGRATION
# =========================================================

def test_predict_returns_xgboost_shap_reasons(
    monkeypatch,
):

    monkeypatch.delenv(
        "DATABASE_URL",
        raising=False,
    )

    monkeypatch.setenv(
        "MODEL_PATH",
        "does-not-exist.joblib",
    )

    monkeypatch.setenv(
        "DEMO_MODEL",
        "1",
    )

    with TestClient(api_main.app) as client:

        client.app.state.bundle = {
            "feature_cols": [
                "out_contacts"
            ],
            "metadata": {
                "model_name": "xgboost",
                "window_hours": 24,
                "threshold": 0.4,
            },
        }

        client.app.state.xai_background = (
            pd.DataFrame({
                "out_contacts": [
                    5.0,
                    10.0,
                    15.0,
                ],
            })
        )

        monkeypatch.setattr(
            api_main,
            "score",
            lambda bundle, rows: (
                "xgboost",
                [0.95],
            ),
        )

        def fake_explain_xgboost_alert(
            bundle,
            features,
            training_background,
            sim_id,
            threshold,
            expected_score,
        ):

            assert sim_id == "SIM_XAI_TEST"

            assert expected_score == 0.95

            assert threshold == 0.4

            return {
                "explanation": (
                    sample_explanation()
                ),
                "reasons": [
                    "Outgoing call count increased the model score."
                ],
            }

        monkeypatch.setattr(
            api_main,
            "explain_xgboost_alert",
            fake_explain_xgboost_alert,
        )

        response = client.post(
            "/predict",
            json={
                "rows": [
                    {
                        "run_id": "xai_test_run",
                        "sim_id": "SIM_XAI_TEST",
                        "window_hours": 24,
                        "features": {
                            "out_contacts": 45.0,
                        },
                    }
                ]
            },
        )

        assert response.status_code == 200

        prediction = response.json()[
            "predictions"
        ][0]

        assert prediction["is_alert"] is True

        assert prediction["score"] == 0.95

        assert prediction["reasons"] == [
            "Outgoing call count increased the model score."
        ]

        # Critical new check:
        # GET /alerts must retain the same evidence.

        alerts = client.get(
            "/alerts"
        ).json()

        saved = next(
            item
            for item in alerts
            if item["sim_id"] == "SIM_XAI_TEST"
            and item["run_id"] == "xai_test_run"
        )

        assert saved["reasons"] == (
            prediction["reasons"]
        )

        assert saved["explanation"] is not None

        assert (
            saved["explanation"]["model_name"]
            == "XGBoost"
        )


# =========================================================
# FROZEN THRESHOLD TEST
# =========================================================

def test_xgboost_uses_checkpoint_threshold():

    bundle = {
        "metadata": {
            "threshold": 0.3815728425979614,
        },
    }

    result = api_main.get_model_threshold(
        bundle,
        "xgboost",
    )

    assert result == pytest.approx(
        0.3815728425979614
    )


def test_xgboost_requires_frozen_threshold():

    bundle = {
        "metadata": {},
    }

    with pytest.raises(
        api_main.HTTPException,
    ):

        api_main.get_model_threshold(
            bundle,
            "xgboost",
        )


# =========================================================
# TRAINING BACKGROUND TEST
# =========================================================

def test_shap_background_rejects_validation(
    monkeypatch,
    tmp_path,
):

    path = tmp_path / "training.parquet"

    path.touch()

    monkeypatch.setenv(
        "XAI_TRAIN_PATH",
        str(path),
    )

    bundle = {
        "feature_cols": ["out_calls"],
        "metadata": {
            "model_name": "xgboost",
            "window_hours": 6,
        },
    }

    fake_data = pd.DataFrame({
        "split": [
            "train",
            "validation",
        ],
        "window_hours": [
            6,
            6,
        ],
        "is_window_complete": [
            True,
            True,
        ],
        "out_calls": [
            5.0,
            10.0,
        ],
    })

    monkeypatch.setattr(
        api_main.pd,
        "read_parquet",
        lambda path: fake_data,
    )

    with pytest.raises(
        ValueError,
        match="training rows only",
    ):

        api_main.load_xai_background(
            bundle
        )