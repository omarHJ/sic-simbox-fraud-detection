"""Dashboard tests for case-summary generation and review."""

import pytest
import requests

AppTest = pytest.importorskip(
    "streamlit.testing.v1"
).AppTest


ALERT = {
    "id": 100,
    "run_id": "summary-test-run",
    "sim_id": "SIM_TEST",
    "window_hours": 6,
    "observation_day": 1,
    "score": 0.95,
    "model_name": "xgboost",
    "status": "open",
    "reasons": ["Outgoing call count increased risk."],
    "explanation": {
        "sim_id": "SIM_TEST",
        "run_id": "summary-test-run",
        "window_hours": 6,
        "model_name": "xgboost",
        "fraud_score": 0.95,
        "threshold": 0.4,
        "flagged": True,
        "base_value": 0.0,
        "shap_unit": "log_odds",
        "feature_contributions": [
            {
                "feature": "out_calls",
                "value": 40,
                "shap_value": 1.2,
                "direction": "increases_risk",
            },
        ],
    },
    "summary": None,
}


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def test_dashboard_can_generate_summary(monkeypatch):
    monkeypatch.delenv("CALLS_PATH", raising=False)

    alert = {
        **ALERT,
        "summary": None,
    }

    requests_sent = []

    def fake_request(method, url, **kwargs):

        if method == "GET" and url.endswith("/alerts"):
            return FakeResponse([alert])

        if (
            method == "POST"
            and url.endswith("/alerts/100/summary")
        ):
            requests_sent.append(kwargs["json"])

            alert["summary"] = {
                "summary_id": "summary-test-1",
                "summary_text": "Verified case summary.",
                "generation_method": "deterministic",
                "review_status": "pending_review",
                "reviewed_by": None,
                "review_notes": None,
            }

            return FakeResponse(alert["summary"])

        raise AssertionError(
            f"Unexpected request: {method} {url}"
        )

    monkeypatch.setattr(
        requests,
        "request",
        fake_request,
    )

    app = AppTest.from_file(
        "../dashboard/app.py",
        default_timeout=60,
    ).run()

    assert not app.exception

    button = next(
        button
        for button in app.button
        if button.label == "Generate case summary"
    )

    app = button.click().run()

    assert not app.exception
    assert requests_sent == [{"use_llm": False}]


def test_dashboard_can_request_openrouter(monkeypatch):
    monkeypatch.delenv("CALLS_PATH", raising=False)

    alert = {
        **ALERT,
        "summary": None,
    }

    requests_sent = []

    def fake_request(method, url, **kwargs):

        if method == "GET" and url.endswith("/alerts"):
            return FakeResponse([alert])

        if (
            method == "POST"
            and url.endswith("/alerts/100/summary")
        ):
            requests_sent.append(kwargs["json"])

            alert["summary"] = {
                "summary_id": "summary-test-2",
                "summary_text": "AI-assisted summary.",
                "generation_method": "llm_assisted",
                "review_status": "pending_review",
                "reviewed_by": None,
                "review_notes": None,
            }

            return FakeResponse(alert["summary"])

        raise AssertionError(
            f"Unexpected request: {method} {url}"
        )

    monkeypatch.setattr(
        requests,
        "request",
        fake_request,
    )

    app = AppTest.from_file(
        "../dashboard/app.py",
        default_timeout=60,
    ).run()

    assert not app.exception

    button = next(
        button
        for button in app.button
        if button.label == "Generate AI-assisted summary"
    )

    app = button.click().run()

    assert not app.exception
    assert requests_sent == [{"use_llm": True}]


def test_dashboard_can_approve_summary(monkeypatch):
    monkeypatch.delenv("CALLS_PATH", raising=False)

    alert = {
        **ALERT,
        "summary": {
            "summary_id": "summary-test-3",
            "summary_text": "Verified case summary.",
            "generation_method": "deterministic",
            "review_status": "pending_review",
            "reviewed_by": None,
            "review_notes": None,
        },
    }

    reviews = []

    def fake_request(method, url, **kwargs):

        if method == "GET" and url.endswith("/alerts"):
            return FakeResponse([alert])

        if (
            method == "PATCH"
            and url.endswith("/alerts/100/summary")
        ):
            reviews.append(kwargs["json"])

            alert["summary"]["review_status"] = "approved"
            alert["summary"]["reviewed_by"] = (
                kwargs["json"]["reviewer"]
            )

            return FakeResponse(alert["summary"])

        raise AssertionError(
            f"Unexpected request: {method} {url}"
        )

    monkeypatch.setattr(
        requests,
        "request",
        fake_request,
    )

    app = AppTest.from_file(
        "../dashboard/app.py",
        default_timeout=60,
    ).run()

    assert not app.exception

    reviewer = next(
        item
        for item in app.text_input
        if item.label == "Reviewer name"
    )

    app = reviewer.set_value(
        "Test Analyst"
    ).run()

    button = next(
        button
        for button in app.button
        if button.label == "Approve summary"
    )

    app = button.click().run()

    assert not app.exception

    assert reviews == [
        {
            "decision": "approved",
            "reviewer": "Test Analyst",
            "notes": None,
        }
    ]

    # Approval must not confirm fraud.
    assert alert["status"] == "open"


def test_dashboard_can_reject_summary(monkeypatch):
    monkeypatch.delenv("CALLS_PATH", raising=False)

    alert = {
        **ALERT,
        "summary": {
            "summary_id": "summary-test-4",
            "summary_text": "Verified case summary.",
            "generation_method": "deterministic",
            "review_status": "pending_review",
            "reviewed_by": None,
            "review_notes": None,
        },
    }

    reviews = []

    def fake_request(method, url, **kwargs):

        if method == "GET" and url.endswith("/alerts"):
            return FakeResponse([alert])

        if (
            method == "PATCH"
            and url.endswith("/alerts/100/summary")
        ):
            reviews.append(kwargs["json"])

            alert["summary"]["review_status"] = "rejected"

            return FakeResponse(alert["summary"])

        raise AssertionError(
            f"Unexpected request: {method} {url}"
        )

    monkeypatch.setattr(
        requests,
        "request",
        fake_request,
    )

    app = AppTest.from_file(
        "../dashboard/app.py",
        default_timeout=60,
    ).run()

    assert not app.exception

    reviewer = next(
        item
        for item in app.text_input
        if item.label == "Reviewer name"
    )

    app = reviewer.set_value(
        "Test Analyst"
    ).run()

    notes = next(
        item
        for item in app.text_area
        if "Review notes" in item.label
    )

    app = notes.set_value(
        "Needs further investigation."
    ).run()

    button = next(
        button
        for button in app.button
        if button.label == "Reject summary"
    )

    app = button.click().run()

    assert not app.exception

    assert reviews == [
        {
            "decision": "rejected",
            "reviewer": "Test Analyst",
            "notes": "Needs further investigation.",
        }
    ]

    assert alert["status"] == "open"