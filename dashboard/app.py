import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st
from fpdf import FPDF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets "streamlit run dashboard/app.py" import src
from src.features.call_network import build_call_network, network_to_dot  # noqa: E402

API = os.getenv("API_URL", "http://localhost:8000")
# Optional CSV of call records for the network view, used when nothing is uploaded
# (columns run_id, caller_id, callee_id, timestamp, and optionally CDR_type and duration_seconds).
CALLS_PATH = os.getenv("CALLS_PATH")
KEYS = ["run_id", "sim_id", "window_hours", "observation_day"]


def call(method, path, **kwargs):
    try:
        timeout = kwargs.pop("timeout", 60)
        response = requests.request(method, API + path, timeout=timeout, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as error:
        detail = error.response.text if error.response is not None else str(error)
        st.error(f"API request failed: {detail}")
        st.stop()


@st.cache_data
def load_calls(source):
    calls = pd.read_csv(source, dtype={"run_id": str, "caller_id": str, "callee_id": str})
    calls["timestamp"] = pd.to_datetime(calls["timestamp"], utc=True, errors="coerce")
    return calls

def pdf_report(alert):
    """Generate an alert PDF, including approved summaries only."""

    def clean(value):
        return (
            str(value)
            .encode("latin-1", "replace")
            .decode("latin-1")
        )

    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Helvetica", size=14)
    pdf.cell(
        0, 10,
        "SIM-box alert report",
        new_x="LMARGIN",
        new_y="NEXT",
    )

    pdf.set_font("Helvetica", size=11)

    # Existing alert information.
    # Large evidence dictionaries are displayed separately.
    for key, value in alert.items():
        if key in ("explanation", "reasons", "summary"):
            continue

        pdf.multi_cell(
            0, 8,
            text=clean(f"{key}: {value}"),
            new_x="LMARGIN",
            new_y="NEXT",
        )

    # Existing SHAP reasons.
    reasons = alert.get("reasons") or []

    if reasons:
        pdf.ln(5)
        pdf.set_font("Helvetica", style="B", size=12)

        pdf.cell(
            0, 10,
            "Why it was flagged",
            new_x="LMARGIN",
            new_y="NEXT",
        )

        pdf.set_font("Helvetica", size=10)

        for reason in reasons:
            pdf.multi_cell(
                0, 7,
                text=clean(f"- {reason}"),
                new_x="LMARGIN",
                new_y="NEXT",
            )

    # NEW: Include case summaries only after approval.
    summary = alert.get("summary")

    if (
        isinstance(summary, dict)
        and summary.get("review_status") == "approved"
    ):
        pdf.ln(5)
        pdf.set_font("Helvetica", style="B", size=12)

        pdf.cell(
            0, 10,
            "Approved case summary",
            new_x="LMARGIN",
            new_y="NEXT",
        )

        pdf.set_font("Helvetica", size=10)

        pdf.multi_cell(
            0, 7,
            text=clean(summary.get("summary_text", "")),
            new_x="LMARGIN",
            new_y="NEXT",
        )

        pdf.ln(3)

        pdf.multi_cell(
            0, 7,
            text=clean(
                f"Approved by: {summary.get('reviewed_by', 'Unknown')}"
            ),
            new_x="LMARGIN",
            new_y="NEXT",
        )

    return bytes(pdf.output())


def contribution_table(explanation, top=8):
    """The features that moved this SIM's score most, largest first."""
    rows = explanation["feature_contributions"][:top]
    return pd.DataFrame({
        "feature": [r["feature"] for r in rows],
        "value": [r["value"] for r in rows],
        "effect on score": ["raises risk" if r["shap_value"] > 0 else "lowers risk" if r["shap_value"] < 0 else "none"
                            for r in rows],
        "SHAP (log-odds)": [round(r["shap_value"], 3) for r in rows],
    })


st.set_page_config(page_title="Voyager alerts", layout="wide")
st.title("SIM-box alerts")

with st.sidebar:
    upload = st.file_uploader("Score a feature table (CSV)", type="csv")
    if upload and st.button("Score SIMs"):
        table = pd.read_csv(upload, dtype={"run_id": str, "sim_id": str})
        skip = set(KEYS) | {"fraud_label", "is_fraud", "split", "first_activity",
                            "run_end", "observed_hours", "is_window_complete", "seen_in_train"}
        features = [c for c in table.columns if c not in skip]
        rows = []
        for record in table.astype(object).where(table.notna(), None).to_dict("records"):
            row = {k: record[k] for k in KEYS if k in record}
            row["features"] = {c: record[c] for c in features}
            rows.append(row)
        result = call("POST", "/predict", json={"rows": rows})
        found = sum(p["is_alert"] for p in result["predictions"])
        st.success(f"{found} alerts from {len(rows)} rows ({result['model_name']})")
    calls_file = st.file_uploader("Call records for network view (CSV)", type="csv")

alerts = call("GET", "/alerts")
if not alerts:
    st.info("No alerts yet. Upload a feature table in the sidebar to score SIMs.")
    st.stop()

table = pd.DataFrame(alerts).drop(
    columns=["explanation", "summary"],
    errors="ignore",
)
if "reasons" in table:
    table["reasons"] = table["reasons"].map(lambda r: "; ".join(r) if isinstance(r, list) else "")
st.dataframe(table, hide_index=True, width="stretch")

by_id = {a["id"]: a for a in alerts}
chosen = st.selectbox(
    "Review alert", list(by_id),
    format_func=lambda i: f"{by_id[i]['sim_id']} (score {by_id[i]['score']:.2f}, {by_id[i]['status']})",
)
alert = by_id[chosen]

confirm, dismiss, report = st.columns(3)
for column, label, status in [(confirm, "Confirm fraud", "confirmed"), (dismiss, "Dismiss", "dismissed")]:
    if column.button(label):
        call("PATCH", f"/alerts/{chosen}", json={"status": status})
        st.rerun()
report.download_button("Download PDF", pdf_report(alert), f"alert_{chosen}.pdf", "application/pdf")

st.subheader("Why it was flagged")
explanation = alert.get("explanation")
if not explanation:
    st.caption("No explanation for this alert. The model in use does not provide SHAP values.")
else:
    for reason in alert.get("reasons") or []:
        st.markdown(f"- {reason}")
    shap_table = contribution_table(explanation)
    bars = shap_table.rename(columns={"SHAP (log-odds)": "shap"})
    st.altair_chart(
        alt.Chart(bars).mark_bar().encode(
            x=alt.X("shap:Q", title="SHAP value (log-odds)"),
            y=alt.Y("feature:N", sort=None, title=None),      # biggest effect first
            color=alt.condition("datum.shap > 0", alt.value("#f47230"), alt.value("#8a8a8a")),
            tooltip=["feature", "value", "shap"],
        ),
        width="stretch",
    )
    st.dataframe(shap_table, hide_index=True, width="stretch")
    st.caption(
        f"Score {explanation['fraud_score']:.3f}, alert threshold {explanation['threshold']:.3f} "
        f"({explanation['model_name']}, {explanation['window_hours']} h window). "
        "SHAP values show how much each feature pushed the score up or down. "
        "They explain the model; they do not prove fraud."
    )
# =========================================================
# CASE SUMMARY GENERATION AND ANALYST REVIEW
# =========================================================

st.subheader("Case summary")

summary = alert.get("summary")
summary_url = f"/alerts/{chosen}/summary"


# ---------------------------------------------------------
# GENERATE SUMMARY
# ---------------------------------------------------------

if summary is None:

    if not explanation:
        st.caption(
            "A case summary requires a saved SHAP explanation."
        )

    else:
        st.caption(
            "Generate an evidence-based summary using "
            "the existing SHAP explanation."
        )

        offline_col, ai_col = st.columns(2)

        if offline_col.button(
            "Generate case summary",
            key=f"generate_summary_{chosen}",
        ):
            call(
                "POST",
                summary_url,
                json={"use_llm": False},
            )

            st.rerun()

        if ai_col.button(
            "Generate AI-assisted summary",
            key=f"generate_ai_summary_{chosen}",
        ):
            call(
                "POST",
                summary_url,
                json={"use_llm": True},
                timeout=120,
            )

            st.rerun()

        st.caption(
            "AI-assisted generation uses OpenRouter. "
            "If the LLM fails, the backend uses a "
            "verified deterministic fallback."
        )


# ---------------------------------------------------------
# DISPLAY SAVED SUMMARY
# ---------------------------------------------------------

else:

    status = summary.get("review_status", "unknown")

    method = summary.get(
        "generation_method",
        "unknown",
    )

    if status == "pending_review":
        st.info(
            "This summary is awaiting analyst approval."
        )

    elif status == "approved":
        st.success(
            "This case summary has been approved."
        )

    elif status == "rejected":
        st.warning(
            "This case summary was rejected."
        )

    st.write(
        summary.get("summary_text", "")
    )

    st.caption(
        f"Generation method: {method}"
    )

    if summary.get("generation_warning"):
        st.warning(
            summary["generation_warning"]
        )

    # -----------------------------------------------------
    # APPROVE OR REJECT
    # -----------------------------------------------------

    if status == "pending_review":

        st.markdown("**Analyst summary review**")

        reviewer = st.text_input(
            "Reviewer name",
            key=f"summary_reviewer_{chosen}",
        )

        notes = st.text_area(
            "Review notes (required for rejection)",
            key=f"summary_notes_{chosen}",
        )

        approve_col, reject_col = st.columns(2)

        if approve_col.button(
            "Approve summary",
            key=f"approve_summary_{chosen}",
        ):

            if not reviewer.strip():
                st.error(
                    "Please enter your name."
                )

            else:
                call(
                    "PATCH",
                    summary_url,
                    json={
                        "decision": "approved",
                        "reviewer": reviewer.strip(),
                        "notes": notes.strip() or None,
                    },
                )

                st.rerun()

        if reject_col.button(
            "Reject summary",
            key=f"reject_summary_{chosen}",
        ):

            if not reviewer.strip():
                st.error(
                    "Please enter your name."
                )

            elif not notes.strip():
                st.error(
                    "Please enter a reason for rejection."
                )

            else:
                call(
                    "PATCH",
                    summary_url,
                    json={
                        "decision": "rejected",
                        "reviewer": reviewer.strip(),
                        "notes": notes.strip(),
                    },
                )

                st.rerun()

    # -----------------------------------------------------
    # ALREADY REVIEWED
    # -----------------------------------------------------

    elif status in ("approved", "rejected"):

        st.caption(
            f"Reviewed by: {summary.get('reviewed_by', 'Unknown')}"
        )

        if summary.get("review_notes"):
            st.write(
                "**Review notes:**",
                summary["review_notes"],
            )

        st.caption(
            "Summary approval is separate from "
            "confirming whether the SIM committed fraud."
        )
st.subheader("Call network")
source = calls_file if calls_file is not None else CALLS_PATH
if source is None:
    st.caption("Upload call records in the sidebar to see this SIM's contacts.")
else:
    calls = load_calls(source)
    run_calls = calls[calls["run_id"] == str(alert["run_id"])]
    if run_calls.empty:
        st.caption(f"No call records for run {alert['run_id']} in the call records file.")
    else:
        try:
            network = build_call_network(run_calls, alert["sim_id"], window_hours=int(alert["window_hours"]))
        except (KeyError, ValueError) as error:
            st.caption(f"No call network for this SIM: {error}")
        else:
            share = network["callback_share"]
            shown = "" if network["contacts_shown"] == network["contacts"] else (
                f" Showing the {network['contacts_shown']} contacts with the most calls."
            )
            st.caption(
                f"First {network['window_hours']} h after the SIM's first activity, voice calls only: "
                f"called {network['out_contacts']} numbers, called by {network['in_contacts']}, "
                f"callback share {'none' if share is None else f'{share:.0%}'}.{shown}"
            )
            st.graphviz_chart(network_to_dot(network))
            st.caption(
                "Orange: this SIM. Grey: the SIM called them. White box: they called the SIM. "
                "Green: both called each other. Numbers on arrows are calls. Thin grey arrows are calls between contacts."
            )
            with st.expander("Network data (JSON)"):
                st.json(network)
