import math

import pytest

from api.case_summaries import (
    create_alert_case_summary,
    review_alert_case_summary,
)


# =========================================================
# FICTIONAL ALERT
# =========================================================

def sample_alert():

    base_value = -0.5

    contributions = [
        1.2,
        0.8,
        -0.3,
    ]

    log_odds = base_value + sum(contributions)

    probability = 1 / (
        1 + math.exp(-log_odds)
    )

    explanation = {
        "sim_id": "SIM_TEST",
        "model_name": "XGBoost",
        "fraud_score": probability,
        "threshold": 0.4,
        "flagged": True,
        "base_value": base_value,
        "shap_unit": "log_odds",
        "window_hours": 6,
        "feature_contributions": [
            {
                "feature": "out_calls",
                "value": 40.0,
                "shap_value": 1.2,
                "direction": "increases_risk",
            },
            {
                "feature": "data_volume",
                "value": 250.0,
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

    return {
        "id": 1,
        "run_id": "TEST_RUN",
        "sim_id": "SIM_TEST",
        "window_hours": 6,
        "observation_day": 1,
        "score": probability,
        "model_name": "xgboost",
        "status": "open",
        "explanation": explanation,
    }


# =========================================================
# DETERMINISTIC SUMMARY
# =========================================================

def test_creates_verified_case_summary():

    alert = sample_alert()

    summary = create_alert_case_summary(alert)

    assert summary["sim_id"] == "SIM_TEST"

    assert summary["model_name"] == "XGBoost"

    assert summary["generation_method"] == (
        "deterministic"
    )

    assert summary["review_status"] == (
        "pending_review"
    )

    assert summary["reviewed_by"] is None

    assert (
        "outgoing call count"
        in summary["summary_text"].lower()
    )

    assert (
        "does not establish"
        in summary["summary_text"].lower()
    )


# =========================================================
# REQUIRE SHAP EVIDENCE
# =========================================================

def test_rejects_missing_explanation():

    alert = sample_alert()

    alert["explanation"] = None

    with pytest.raises(
        ValueError,
        match="no SHAP explanation",
    ):
        create_alert_case_summary(alert)


# =========================================================
# VERIFY ALERT OWNERSHIP
# =========================================================

def test_rejects_wrong_sim():

    alert = sample_alert()

    alert["sim_id"] = "ANOTHER_SIM"

    with pytest.raises(
        ValueError,
        match="different SIM",
    ):
        create_alert_case_summary(alert)


def test_rejects_wrong_fraud_score():

    alert = sample_alert()

    alert["score"] = 0.5

    with pytest.raises(
        ValueError,
        match="differs",
    ):
        create_alert_case_summary(alert)


def test_rejects_wrong_window():

    alert = sample_alert()

    alert["window_hours"] = 1

    with pytest.raises(
        ValueError,
        match="window",
    ):
        create_alert_case_summary(alert)


# =========================================================
# MOCKED LLM INTEGRATION
# =========================================================

def test_llm_assisted_summary():

    alert = sample_alert()

    def fake_llm(prompt):

        assert "evidence" in prompt.lower()

        return {
            "positive": ["E1"],
            "negative": ["E3"],
            "style": "brief",
        }

    summary = create_alert_case_summary(
        alert,
        enable_llm=True,
        llm=fake_llm,
    )

    assert summary["generation_method"] == (
        "llm_assisted"
    )

    assert summary["review_status"] == (
        "pending_review"
    )

    assert (
        "outgoing call count"
        in summary["summary_text"].lower()
    )


# =========================================================
# ANALYST REVIEW
# =========================================================

def test_analyst_can_approve_summary():

    alert = sample_alert()

    summary = create_alert_case_summary(alert)

    reviewed = review_alert_case_summary(
        summary,
        decision="approved",
        reviewer="Test Analyst",
    )

    assert reviewed["review_status"] == (
        "approved"
    )

    assert reviewed["reviewed_by"] == (
        "Test Analyst"
    )

    # Reviewing the summary must not change
    # the underlying fraud alert.
    assert alert["status"] == "open"

    # The original draft is not modified.
    assert summary["review_status"] == (
        "pending_review"
    )


def test_analyst_can_reject_summary():

    summary = create_alert_case_summary(
        sample_alert()
    )

    reviewed = review_alert_case_summary(
        summary,
        decision="rejected",
        reviewer="Test Analyst",
        notes="Evidence requires further investigation.",
    )

    assert reviewed["review_status"] == (
        "rejected"
    )

    assert reviewed["review_notes"] == (
        "Evidence requires further investigation."
    )