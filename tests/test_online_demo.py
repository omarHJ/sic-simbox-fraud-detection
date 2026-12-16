"""The online demo: API and dashboard in one app, with the model files stored in the repo."""
import os
import socket
import sys

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

# The saved XGBoost files load on Linux only. On Windows, set MODEL_DIR to run this test.
pytestmark = pytest.mark.skipif(sys.platform == "win32" and "MODEL_DIR" not in os.environ,
                                reason="the model files were saved on Linux")


def button(app, label):
    return next(b for b in app.button if b.label == label)


def metrics(app):
    return [m.value for m in app.metric][:3]          # open, confirmed, dismissed


def test_online_demo_shows_alerts_and_can_be_reset(monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("DEMO_API_PORT", str(port))
    for name in ("API_URL", "CALLS_PATH", "MODEL_DIR", "DATABASE_URL", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(name, os.environ.get(name, ""))       # restored after the test
    if not os.environ["MODEL_DIR"]:
        monkeypatch.delenv("MODEL_DIR")

    app = AppTest.from_file("../streamlit_app.py", default_timeout=180).run()
    assert not app.exception
    assert not os.environ["OPENROUTER_API_KEY"]                   # no secret set: template summaries

    app.secrets["OPENROUTER_API_KEY"] = "not-a-real-key"
    app = app.run()
    assert not app.exception
    assert os.environ["OPENROUTER_API_KEY"] == "not-a-real-key"
    assert metrics(app) == ["30", "0", "0"]
    assert len(app.get("graphviz_chart")) == 1                    # the demo call records are loaded

    app = button(app, "Generate case summary").click().run()
    assert not app.exception
    assert any("awaiting analyst approval" in i.value for i in app.info)

    app = button(app, "Confirm fraud").click().run()
    assert metrics(app) == ["29", "1", "0"]

    app = button(app, "Reset the demo").click().run()
    assert not app.exception
    assert metrics(app) == ["30", "0", "0"]


@pytest.fixture(autouse=True)
def empty_alert_store():
    from api import db
    yield
    db._memory.clear()
