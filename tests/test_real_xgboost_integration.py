"""Real XGBoost + SHAP + case summary integration smoke test.

Uses the trained 6-hour checkpoint and TRAINING data only.
Does not evaluate the held-out test set.
Does not contact OpenRouter.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from api import db
from api.main import app


CHECKPOINT = Path(
    "models/checkpoints/portable_xgboost/xgboost_6h.joblib"
)

TRAIN_PATH = Path(
    "data/processed/train_features.parquet"
)

@pytest.mark.skipif(
    not CHECKPOINT.is_file() or not TRAIN_PATH.is_file(),
    reason=(
        "Requires local XGBoost checkpoint "
        "and training feature data."
    ),
)
def test_real_xgboost_shap_and_summary(monkeypatch):
    # -----------------------------------------------------
    # 1. Verify required local files
    # -----------------------------------------------------

    assert CHECKPOINT.is_file(), (
        f"Checkpoint not found: {CHECKPOINT}"
    )

    assert TRAIN_PATH.is_file(), (
        f"Training data not found: {TRAIN_PATH}"
    )

    # -----------------------------------------------------
    # 2. Load the trained XGBoost model
    # -----------------------------------------------------

    bundle = joblib.load(CHECKPOINT)

    metadata = bundle["metadata"]
    feature_cols = bundle["feature_cols"]

    assert metadata["model_name"] == "xgboost"
    assert metadata["window_hours"] == 6
    assert len(feature_cols) == 16

    threshold = float(metadata["threshold"])

    # -----------------------------------------------------
    # 3. Load training observations only
    # -----------------------------------------------------

    training = pd.read_parquet(TRAIN_PATH)

    assert (
        training["split"]
        .astype(str)
        .str.lower()
        .eq("train")
        .all()
    ), "The background contains non-training rows."

    # Select complete six-hour training observations.
    # These are used only for an integration smoke test.

    eligible = training.loc[
        training["window_hours"].eq(6)
        & training["is_window_complete"].eq(True)
        & training["is_fraud"].eq(1)
    ].copy()

    assert not eligible.empty, (
        "No eligible six-hour fraud observations "
        "were found in training."
    )

    # -----------------------------------------------------
    # 4. Find a flagged training example
    # -----------------------------------------------------

    scores = bundle["pipeline"].predict_proba(
        eligible[feature_cols]
    )[:, 1]

    best_index = int(np.argmax(scores))

    example = eligible.iloc[best_index]

    expected_score = float(scores[best_index])

    assert expected_score >= threshold, (
        "No eligible training fraud observation was "
        "flagged by the saved checkpoint."
    )

    features = {}

    for column in feature_cols:
        value = example[column]

        features[column] = (
            None
            if pd.isna(value)
            else float(value)
        )

    # -----------------------------------------------------
    # 5. Configure the real API
    # -----------------------------------------------------

    monkeypatch.delenv(
        "DATABASE_URL",
        raising=False,
    )

    monkeypatch.delenv(
        "DEMO_MODEL",
        raising=False,
    )

    monkeypatch.setenv(
        "MODEL_PATH",
        str(CHECKPOINT),
    )

    monkeypatch.setenv(
        "XAI_TRAIN_PATH",
        str(TRAIN_PATH),
    )

    db._memory.clear()

    try:
        with TestClient(app) as client:

            # ---------------------------------------------
            # 6. Request a real prediction
            # ---------------------------------------------

            response = client.post(
                "/predict",
                json={
                    "rows": [
                        {
                            "run_id": str(
                                example["run_id"]
                            ),
                            "sim_id": str(
                                example["sim_id"]
                            ),
                            "window_hours": 6,
                            "observation_day": 1,
                            "features": features,
                        }
                    ]
                },
            )

            assert response.status_code == 200, (
                response.text
            )

            prediction = response.json()[
                "predictions"
            ][0]

            assert prediction["is_alert"] is True

            assert prediction["score"] == pytest.approx(
                expected_score,
                rel=1e-5,
            )

            # SHAP reasons must come from the real model.
            assert prediction["reasons"], (
                "The real prediction has no SHAP reasons."
            )

            # ---------------------------------------------
            # 7. Retrieve saved SHAP evidence
            # ---------------------------------------------

            alerts = client.get("/alerts").json()

            assert alerts, (
                "The alert was not saved."
            )

            alert = next(
                item
                for item in alerts
                if item["sim_id"]
                == str(example["sim_id"])
                and item["run_id"]
                == str(example["run_id"])
            )

            assert alert["reasons"] == (
                prediction["reasons"]
            )

            explanation = alert["explanation"]

            assert explanation is not None

            assert explanation["fraud_score"] == (
                pytest.approx(expected_score, rel=1e-5)
            )

            assert (
                explanation["model_name"]
                == "XGBoost"
            )

            # ---------------------------------------------
            # 8. Generate a real evidence-based summary
            # ---------------------------------------------

            summary_url = (
                f"/alerts/{alert['id']}/summary"
            )

            summary_response = client.post(
                summary_url,
                json={
                    "use_llm": False,
                },
            )

            assert summary_response.status_code == 200, (
                summary_response.text
            )

            summary = summary_response.json()

            assert summary["review_status"] == (
                "pending_review"
            )

            assert summary["generation_method"] == (
                "deterministic"
            )

            assert summary["summary_text"]

            # ---------------------------------------------
            # 9. Approve the summary
            # ---------------------------------------------

            review_response = client.patch(
                summary_url,
                json={
                    "decision": "approved",
                    "reviewer": "Integration Test Analyst",
                },
            )

            assert review_response.status_code == 200, (
                review_response.text
            )

            reviewed = review_response.json()

            assert reviewed["review_status"] == (
                "approved"
            )

            # Summary approval must not confirm fraud.
            saved_alert = db.get_alert(alert["id"])

            assert saved_alert["status"] == "open"

            # ---------------------------------------------
            # 10. Display verification results
            # ---------------------------------------------

            print("\nREAL XGBOOST INTEGRATION CHECK")
            print("-----------------------------")

            print(
                f"Window: 6 hours"
            )

            print(
                f"Fraud score: {expected_score:.4f}"
            )

            print(
                f"Checkpoint threshold: {threshold:.4f}"
            )

            print(
                f"SHAP reasons: "
                f"{len(prediction['reasons'])}"
            )

            for reason in prediction["reasons"]:
                print(f"- {reason}")

            print(
                f"Summary status: "
                f"{reviewed['review_status']}"
            )

            print(
                "Fraud review status: open"
            )

    finally:
        db._memory.clear()