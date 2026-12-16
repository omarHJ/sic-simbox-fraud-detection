"""Online demo: the API and the dashboard in one Streamlit app.

Streamlit Community Cloud runs a single app and has no database. This file starts the
same FastAPI service inside the app, loads the demo alerts, and then runs the normal
dashboard. Alerts are kept in memory, so they go back to the start when the app restarts.

Local run: streamlit run streamlit_app.py
"""
import os
import sys
import threading
import time
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "deploy" / "demo"
PORT = int(os.getenv("DEMO_API_PORT", "8000"))
API = f"http://127.0.0.1:{PORT}"

sys.path.insert(0, str(ROOT))
os.environ["API_URL"] = API
os.environ["CALLS_PATH"] = str(DEMO / "calls.csv.gz")
os.environ.setdefault("MODEL_DIR", str(ROOT / "deploy" / "models"))
os.environ.pop("DATABASE_URL", None)          # the online demo keeps its alerts in memory

import pandas as pd  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402
import uvicorn  # noqa: E402

from api import db  # noqa: E402
from api.main import app as api_app  # noqa: E402
from dashboard.scoring import score_table  # noqa: E402


def load_demo_alerts():
    """Score the demo run, so a visitor sees alerts straight away."""
    table = pd.read_csv(DEMO / "features.csv.gz", dtype={"run_id": str, "sim_id": str})

    def post(rows):
        response = requests.post(f"{API}/predict", json={"rows": rows}, timeout=300)
        response.raise_for_status()
        return response.json()

    return score_table(table, post)


def use_ai_key():
    """Hand the OpenRouter key from the host's private Secrets box to the API, if there is one."""
    try:
        key = st.secrets.get("OPENROUTER_API_KEY", "")
    except FileNotFoundError:                 # no secrets set: summaries use the template text
        return
    if key:
        os.environ["OPENROUTER_API_KEY"] = key


@st.cache_resource(show_spinner="Starting the demo (about a minute after a long break)...")
def start_api():
    """Start the API once per app process, load the demo alerts and return a clean copy of them."""
    server = uvicorn.Server(uvicorn.Config(api_app, host="127.0.0.1", port=PORT, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    deadline = time.time() + 60
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("The API did not start.")
        time.sleep(0.2)
    load_demo_alerts()
    return deepcopy(db._memory)


use_ai_key()
clean_alerts = start_api()


def reset_demo():
    db._memory[:] = deepcopy(clean_alerts)
    st.session_state["flash"] = "The demo is back to the start."


with st.sidebar:
    st.info("**Online demo.** Simulated data (FraudZen, CC BY 4.0), no real customers. "
            "Every visitor shares the same alerts.")
    st.button("Reset the demo", width="stretch", on_click=reset_demo)

# Run the normal dashboard in its own namespace (runpy is not safe with several visitors at once).
page = ROOT / "dashboard" / "app.py"
exec(compile(page.read_text(encoding="utf-8"), str(page), "exec"), {"__name__": "__main__", "__file__": str(page)})
