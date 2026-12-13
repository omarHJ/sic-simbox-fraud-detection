import pandas as pd
import pytest
import requests

AppTest = pytest.importorskip(
    "streamlit.testing.v1"
).AppTest


ALERT = {
    "id": 1,
    "run_id": "run-1",
    "sim_id": "24400500001",
    "window_hours": 24,
    "observation_day": 1,
    "score": 0.97,
    "model_name": "hist_gb",
    "status": "open",
}


class _Response:

    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


# =========================================================
# EXISTING CALL NETWORK TEST
# =========================================================

def test_dashboard_draws_the_call_network_of_an_alert(
    tmp_path,
    monkeypatch,
):

    calls = pd.DataFrame({
        "run_id": "run-1",

        "caller_id": [
            "+24400500001",
            "+24400500001",
            "+24400500002",
            "+24400500001",
        ],

        "callee_id": [
            "+24400500002",
            "+24400500003",
            "+24400500001",
            "+24400500001",
        ],

        "timestamp": pd.to_datetime([
            "2021-03-17 00:00",
            "2021-03-17 01:00",
            "2021-03-17 02:00",
            "2021-03-17 03:00",
        ]),

        "CDR_type": [
            "MOC",
            "MOC",
            "MOC",
            "DATA",
        ],

        "duration_seconds": [
            30,
            40,
            50,
            0,
        ],
    })

    path = tmp_path / "calls.csv"

    calls.to_csv(
        path,
        index=False,
    )

    monkeypatch.setenv(
        "CALLS_PATH",
        str(path),
    )

    monkeypatch.setattr(
        requests,
        "request",
        lambda method, url, **kwargs: (
            _Response(
                [ALERT]
                if url.endswith("/alerts")
                else {}
            )
        ),
    )

    app = AppTest.from_file(
        "../dashboard/app.py",
        default_timeout=60,
    ).run()

    assert not app.exception

    charts = app.get(
        "graphviz_chart"
    )

    assert len(charts) == 1

    dot = charts[0].proto.spec

    assert '"24400500001"' in dot
    assert '"24400500002"' in dot
    assert '"24400500003"' in dot

    # DATA records must not create call edges.

    assert (
        '"24400500001" -> "24400500001"'
        not in dot
    )

    assert any(
        "called 2 numbers, called by 1"
        in caption.value
        for caption in app.caption
    )


# =========================================================
# NEW SHAP DASHBOARD TEST
# =========================================================

def test_dashboard_displays_shap_reasons(
    monkeypatch,
):

    monkeypatch.delenv(
        "CALLS_PATH",
        raising=False,
    )

    alert = {
        **ALERT,
        "model_name": "xgboost",
        "reasons": [
            (
                "Outgoing call count (40) "
                "increased the model score."
            ),
            (
                "Internet data volume (250) "
                "increased the model score."
            ),
        ],
        "explanation": {
            "sim_id": "24400500001",
            "model_name": "XGBoost",
        },
    }

    monkeypatch.setattr(
        requests,
        "request",
        lambda method, url, **kwargs: (
            _Response(
                [alert]
                if url.endswith("/alerts")
                else {}
            )
        ),
    )

    app = AppTest.from_file(
        "../dashboard/app.py",
        default_timeout=60,
    ).run()

    assert not app.exception

    rendered_text = "\n".join(
        element.value
        for element in app.markdown
    )

    assert (
        "Outgoing call count"
        in rendered_text
    )

    assert (
        "Internet data volume"
        in rendered_text
    )

    assert any(
        "do not prove"
        in caption.value
        for caption in app.caption
    )


# =========================================================
# NO-EXPLANATION FALLBACK TEST
# =========================================================

def test_dashboard_handles_missing_shap_reasons(
    monkeypatch,
):

    monkeypatch.delenv(
        "CALLS_PATH",
        raising=False,
    )

    monkeypatch.setattr(
        requests,
        "request",
        lambda method, url, **kwargs: (
            _Response(
                [ALERT]
                if url.endswith("/alerts")
                else {}
            )
        ),
    )

    app = AppTest.from_file(
        "../dashboard/app.py",
        default_timeout=60,
    ).run()

    assert not app.exception

    assert any(
        "No SHAP explanation is available"
        in caption.value
        for caption in app.caption
    )
# =========================================================
# SUMMARY GENERATION BUTTON
# =========================================================

def test_dashboard_can_generate_case_summary(
    monkeypatch,
):
    monkeypatch.delenv(
        "CALLS_PATH",
        raising=False,
    )

    alert = {
        **ALERT,
        "model_name": "xgboost",
        "reasons": [
            "Outgoing call count increased risk."
        ],
        "explanation": {
            "sim_id": "24400500001",
            "model_name": "XGBoost",
        },
        "summary": None,
    }

    calls = []

    def fake_request(method, url, **kwargs):
        if method == "GET" and url.endswith("/alerts"):
            return _Response([alert])

        if (
            method == "POST"
            and url.endswith("/alerts/1/summary")
        ):
            calls.append(kwargs["json"])

            alert["summary"] = {
                "summary_id": "test-summary-1",
                "summary_text": (
                    "The SIM was flagged because "
                    "of unusual outgoing call activity."
                ),
                "generation_method": "deterministic",
                "generation_warning": None,
                "review_status": "pending_review",
                "reviewed_by": None,
                "reviewed_at": None,
                "review_notes": None,
            }

            return _Response(alert["summary"])

        raise AssertionError(
            f"Unexpected API request: {method} {url}"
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

    generate_button = next(
        button
        for button in app.button
        if button.label == "Generate case summary"
    )

    app = generate_button.click().run()

    assert not app.exception

    assert calls == [
        {"use_llm": False}
    ]

    assert (
        alert["summary"]["review_status"]
        == "pending_review"
    )


# =========================================================
# SUMMARY APPROVAL BUTTON
# =========================================================

def test_dashboard_can_approve_summary(
    monkeypatch,
):
    monkeypatch.delenv(
        "CALLS_PATH",
        raising=False,
    )

    alert = {
        **ALERT,
        "model_name": "xgboost",
        "reasons": [
            "Outgoing call count increased risk."
        ],
        "explanation": {
            "sim_id": "24400500001",
            "model_name": "XGBoost",
        },
        "summary": {
            "summary_id": "test-summary-2",
            "summary_text": (
                "The SIM was flagged due to "
                "unusual outgoing call activity."
            ),
            "generation_method": "deterministic",
            "generation_warning": None,
            "review_status": "pending_review",
            "reviewed_by": None,
            "reviewed_at": None,
            "review_notes": None,
        },
    }

    review_requests = []

    def fake_request(method, url, **kwargs):
        if method == "GET" and url.endswith("/alerts"):
            return _Response([alert])

        if (
            method == "PATCH"
            and url.endswith("/alerts/1/summary")
        ):
            review_requests.append(kwargs["json"])

            alert["summary"]["review_status"] = "approved"

            alert["summary"]["reviewed_by"] = (
                kwargs["json"]["reviewer"]
            )

            alert["summary"]["reviewed_at"] = (
                "2026-12-13T12:00:00+00:00"
            )

            return _Response(alert["summary"])

        raise AssertionError(
            f"Unexpected API request: {method} {url}"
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

    reviewer_input = next(
        item
        for item in app.text_input
        if item.label == "Reviewer name"
    )

    app = reviewer_input.set_value(
        "Test Analyst"
    ).run()

    approve_button = next(
        button
        for button in app.button
        if button.label == "Approve summary"
    )

    app = approve_button.click().run()

    assert not app.exception

    assert review_requests == [
        {
            "decision": "approved",
            "reviewer": "Test Analyst",
            "notes": None,
        }
    ]

    # Approval of the summary must not
    # change the underlying fraud decision.

    assert alert["status"] == "open"

    assert (
        alert["summary"]["review_status"]
        == "approved"
    )