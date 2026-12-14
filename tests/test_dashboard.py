import pandas as pd
import pytest
import requests

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

ALERT = {"id": 1, "run_id": "run-1", "sim_id": "24400500001", "window_hours": 24, "observation_day": 1,
         "score": 0.97, "model_name": "hist_gb", "status": "open"}


class _Response:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def test_dashboard_draws_the_call_network_of_an_alert(tmp_path, monkeypatch):
    calls = pd.DataFrame({
        "run_id": "run-1",
        "caller_id": ["+24400500001", "+24400500001", "+24400500002", "+24400500001"],
        "callee_id": ["+24400500002", "+24400500003", "+24400500001", "+24400500001"],
        "timestamp": pd.to_datetime(["2021-03-17 00:00", "2021-03-17 01:00", "2021-03-17 02:00", "2021-03-17 03:00"]),
        "CDR_type": ["MOC", "MOC", "MOC", "DATA"],
        "duration_seconds": [30, 40, 50, 0],
    })
    path = tmp_path / "calls.csv"
    calls.to_csv(path, index=False)
    monkeypatch.setenv("CALLS_PATH", str(path))
    monkeypatch.setattr(requests, "request", lambda method, url, **kwargs: _Response([ALERT] if url.endswith("/alerts") else {}))

    app = AppTest.from_file("../dashboard/app.py", default_timeout=60).run()

    assert not app.exception
    charts = app.get("graphviz_chart")
    assert len(charts) == 1
    dot = charts[0].proto.spec
    assert '"24400500001"' in dot and '"24400500002"' in dot and '"24400500003"' in dot
    assert '"24400500001" -> "24400500001"' not in dot        # the DATA record is not a call
    assert any("called 2 numbers, called by 1" in caption.value for caption in app.caption)


def test_dashboard_shows_why_an_alert_was_flagged(monkeypatch):
    contributions = [
        {"feature": "out_contacts", "value": 55.0, "shap_value": 2.1, "direction": "increases_risk"},
        {"feature": "callback_share", "value": 0.05, "shap_value": 1.2, "direction": "increases_risk"},
        {"feature": "unique_cells", "value": 3.0, "shap_value": -0.4, "direction": "decreases_risk"},
    ]
    explained = {**ALERT, "model_name": "xgboost",
                 "reasons": ["Distinct outgoing contacts: 55", "Callback share: 5%"],
                 "explanation": {"sim_id": ALERT["sim_id"], "run_id": "run-1", "window_hours": 24,
                                 "model_name": "xgboost", "fraud_score": 0.97, "threshold": 0.45, "flagged": True,
                                 "base_value": -3.0, "shap_unit": "log_odds",
                                 "feature_contributions": contributions}}
    monkeypatch.delenv("CALLS_PATH", raising=False)
    monkeypatch.setattr(requests, "request",
                        lambda method, url, **kwargs: _Response([explained] if url.endswith("/alerts") else {}))

    app = AppTest.from_file("../dashboard/app.py", default_timeout=60).run()

    assert not app.exception
    assert [m.value for m in app.markdown if m.value.startswith("- ")] == [
        "- Distinct outgoing contacts: 55", "- Callback share: 5%"]
    assert any("alert threshold 0.450" in caption.value for caption in app.caption)
    table = app.dataframe[0].value                     # the alert list: reasons joined, no raw explanation
    assert "explanation" not in table.columns and table["reasons"][0] == "Distinct outgoing contacts: 55; Callback share: 5%"


def test_confirming_an_alert_opens_the_next_open_one(monkeypatch):
    first = {**ALERT, "id": 1, "sim_id": "24400500001", "score": 0.97}
    second = {**ALERT, "id": 2, "sim_id": "24400500002", "score": 0.80}
    patches = []

    def fake_request(method, url, **kwargs):
        if method == "PATCH":
            patches.append((url, kwargs["json"]))
            first["status"] = kwargs["json"]["status"]
            return _Response({})
        return _Response([first, second])

    monkeypatch.delenv("CALLS_PATH", raising=False)
    monkeypatch.setattr(requests, "request", fake_request)

    app = AppTest.from_file("../dashboard/app.py", default_timeout=60).run()
    assert "24400500001" in app.subheader[-1].value                # highest risk opens first
    app = next(b for b in app.button if b.label == "Confirm fraud").click().run()

    assert not app.exception
    assert patches == [("http://localhost:8000/alerts/1", {"status": "confirmed"})]
    assert "24400500002" in app.subheader[-1].value                # the next open alert
    assert [m.value for m in app.metric][:2] == ["1", "1"]          # 1 open, 1 confirmed
