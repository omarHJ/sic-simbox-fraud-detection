"""Integration tests for summary API routes."""

import math

import pytest

from fastapi.testclient import TestClient

from api import db
from api.main import app


# =========================================================
# TEST CLIENT
# =========================================================

@pytest.fixture
def client(monkeypatch):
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

    db._memory.clear()

    with TestClient(app) as test_client:
        yield test_client

    db._memory.clear()


# =========================================================
# FICTIONAL SAVED ALERT
# =========================================================

def create_test_alert():
    base_value = -0.5

    contributions = [
        1.2,
        0.8,
        -0.3,
    ]

    log_odds = base_value + sum(
        contributions
    )

    probability = (
        1 / (1 + math.exp(-log_odds))
    )

    explanation = {
        "sim_id": "SIM_SUMMARY_TEST",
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

    db.save_alert({
        "run_id": "SUMMARY_TEST_RUN",
        "sim_id": "SIM_SUMMARY_TEST",
        "window_hours": 6,
        "observation_day": 1,
        "score": probability,
        "model_name": "xgboost",
        "reasons": [
            "Outgoing call count increased risk.",
        ],
        "explanation": explanation,
    })

    return db.list_alerts()[0]


# =========================================================
# GENERATION
# =========================================================

def test_generate_summary_and_persist(client):
    alert = create_test_alert()

    response = client.post(
        f"/alerts/{alert['id']}/summary",
        json={
            "use_llm": False,
        },
    )

    assert response.status_code == 200

    summary = response.json()

    assert (
        summary["review_status"]
        == "pending_review"
    )

    assert (
        summary["generation_method"]
        == "deterministic"
    )

    assert (
        "outgoing call count"
        in summary["summary_text"].lower()
    )

    # Must be saved, not just returned once.
    retrieved = client.get(
        f"/alerts/{alert['id']}/summary"
    )

    assert retrieved.status_code == 200

    assert (
        retrieved.json()["summary_id"]
        == summary["summary_id"]
    )

    # The alert listing also contains the summary.
    listed = client.get(
        "/alerts"
    ).json()

    assert (
        listed[0]["summary"]["summary_id"]
        == summary["summary_id"]
    )


def test_repeated_generation_preserves_summary(client):
    alert = create_test_alert()

    url = f"/alerts/{alert['id']}/summary"

    first = client.post(
        url,
        json={"use_llm": False},
    )

    second = client.post(
        url,
        json={"use_llm": False},
    )

    assert first.status_code == 200
    assert second.status_code == 200

    assert (
        first.json()["summary_id"]
        == second.json()["summary_id"]
    )


# =========================================================
# MISSING EVIDENCE
# =========================================================

def test_summary_requires_shap_explanation(client):
    alert = create_test_alert()

    alert["explanation"] = None

    response = client.post(
        f"/alerts/{alert['id']}/summary",
        json={"use_llm": False},
    )

    assert response.status_code == 409

    assert (
        "no SHAP explanation"
        in response.json()["detail"]
    )


# =========================================================
# APPROVAL
# =========================================================

def test_approve_summary_without_confirming_fraud(client):
    alert = create_test_alert()

    url = f"/alerts/{alert['id']}/summary"

    client.post(
        url,
        json={"use_llm": False},
    )

    response = client.patch(
        url,
        json={
            "decision": "approved",
            "reviewer": "Test Analyst",
        },
    )

    assert response.status_code == 200

    approved = response.json()

    assert (
        approved["review_status"]
        == "approved"
    )

    assert (
        approved["reviewed_by"]
        == "Test Analyst"
    )

    saved_alert = db.get_alert(
        alert["id"]
    )

    assert (
        saved_alert["summary"]["review_status"]
        == "approved"
    )

    # Approving summary text must not confirm fraud.
    assert saved_alert["status"] == "open"


# =========================================================
# REJECTION
# =========================================================

def test_rejection_requires_notes(client):
    alert = create_test_alert()

    url = f"/alerts/{alert['id']}/summary"

    client.post(
        url,
        json={"use_llm": False},
    )

    missing_notes = client.patch(
        url,
        json={
            "decision": "rejected",
            "reviewer": "Test Analyst",
        },
    )

    assert missing_notes.status_code == 409

    rejected = client.patch(
        url,
        json={
            "decision": "rejected",
            "reviewer": "Test Analyst",
            "notes": "Needs additional investigation.",
        },
    )

    assert rejected.status_code == 200

    assert (
        rejected.json()["review_status"]
        == "rejected"
    )


# =========================================================
# PREVENT REPEATED REVIEW
# =========================================================

def test_summary_cannot_be_approved_twice(client):
    alert = create_test_alert()

    url = f"/alerts/{alert['id']}/summary"

    client.post(
        url,
        json={"use_llm": False},
    )

    first = client.patch(
        url,
        json={
            "decision": "approved",
            "reviewer": "Analyst One",
        },
    )

    second = client.patch(
        url,
        json={
            "decision": "approved",
            "reviewer": "Analyst Two",
        },
    )

    assert first.status_code == 200
    assert second.status_code == 409


# =========================================================
# RESCORING SAFEGUARD
# =========================================================

def test_rescoring_invalidates_stale_summary(client):
    alert = create_test_alert()

    url = f"/alerts/{alert['id']}/summary"

    client.post(
        url,
        json={"use_llm": False},
    )

    original = db.get_alert(
        alert["id"]
    )

    assert original["summary"] is not None

    # Resaving identical evidence preserves summary.
    db.save_alert({
        "run_id": original["run_id"],
        "sim_id": original["sim_id"],
        "window_hours": original["window_hours"],
        "observation_day": original["observation_day"],
        "score": original["score"],
        "model_name": original["model_name"],
        "reasons": original["reasons"],
        "explanation": original["explanation"],
    })

    assert (
        db.get_alert(alert["id"])["summary"]
        is not None
    )

    # A changed model score invalidates the old summary.
    db.save_alert({
        "run_id": original["run_id"],
        "sim_id": original["sim_id"],
        "window_hours": original["window_hours"],
        "observation_day": original["observation_day"],
        "score": 0.99,
        "model_name": original["model_name"],
        "reasons": original["reasons"],
        "explanation": original["explanation"],
    })

    assert (
        db.get_alert(alert["id"])["summary"]
        is None
    )


# =========================================================
# UNKNOWN ALERT
# =========================================================

def test_unknown_alert_returns_404(client):
    response = client.post(
        "/alerts/99999/summary",
        json={"use_llm": False},
    )

    assert response.status_code == 404