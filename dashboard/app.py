"""Voyager Streamlit dashboard."""

import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from fpdf import FPDF

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1]),
)

from src.features.call_network import (  # noqa: E402
    build_call_network,
    network_to_dot,
)


API = os.getenv(
    "API_URL",
    "http://localhost:8000",
)

CALLS_PATH = os.getenv("CALLS_PATH")

KEYS = [
    "run_id",
    "sim_id",
    "window_hours",
    "observation_day",
]


# =========================================================
# API COMMUNICATION
# =========================================================

def call(method, path, *, timeout=60, **kwargs):
    try:
        response = requests.request(
            method,
            API + path,
            timeout=timeout,
            **kwargs,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:
        detail = (
            error.response.text
            if error.response is not None
            else str(error)
        )

        st.error(
            f"API request failed: {detail}"
        )

        st.stop()


# =========================================================
# CALL RECORDS
# =========================================================

@st.cache_data
def load_calls(source):
    calls = pd.read_csv(
        source,
        dtype={
            "run_id": str,
            "caller_id": str,
            "callee_id": str,
        },
    )

    calls["timestamp"] = pd.to_datetime(
        calls["timestamp"],
        utc=True,
        errors="coerce",
    )

    return calls


# =========================================================
# PDF REPORT
# =========================================================

def pdf_report(alert):
    pdf = FPDF()
    pdf.add_page()

    pdf.set_font(
        "Helvetica",
        size=14,
    )

    pdf.cell(
        0,
        10,
        "SIM-box alert report",
        new_x="LMARGIN",
        new_y="NEXT",
    )

    pdf.set_font(
        "Helvetica",
        size=11,
    )

    # Do not include large JSON dictionaries
    # in the general alert information.

    for key, value in alert.items():
        if key in {
            "reasons",
            "explanation",
            "summary",
        }:
            continue

        text = (
            f"{key}: {value}"
            .encode("latin-1", "replace")
            .decode("latin-1")
        )

        pdf.multi_cell(
            0,
            8,
            text=text,
            new_x="LMARGIN",
            new_y="NEXT",
        )

    # Include SHAP reasons when available.

    reasons = alert.get("reasons") or []

    if reasons:
        pdf.ln(5)

        pdf.set_font(
            "Helvetica",
            style="B",
            size=12,
        )

        pdf.cell(
            0,
            10,
            "SHAP explanation",
            new_x="LMARGIN",
            new_y="NEXT",
        )

        pdf.set_font(
            "Helvetica",
            size=10,
        )

        for index, reason in enumerate(
            reasons,
            start=1,
        ):
            text = (
                f"{index}. {reason}"
                .encode("latin-1", "replace")
                .decode("latin-1")
            )

            pdf.multi_cell(
                0,
                7,
                text=text,
                new_x="LMARGIN",
                new_y="NEXT",
            )

    # Only APPROVED summaries may appear
    # in downloadable reports.

    summary = alert.get("summary")

    if (
        isinstance(summary, dict)
        and summary.get("review_status") == "approved"
    ):
        pdf.ln(5)

        pdf.set_font(
            "Helvetica",
            style="B",
            size=12,
        )

        pdf.cell(
            0,
            10,
            "Approved case summary",
            new_x="LMARGIN",
            new_y="NEXT",
        )

        pdf.set_font(
            "Helvetica",
            size=10,
        )

        text = (
            summary.get("summary_text", "")
            .encode("latin-1", "replace")
            .decode("latin-1")
        )

        pdf.multi_cell(
            0,
            7,
            text=text,
            new_x="LMARGIN",
            new_y="NEXT",
        )

        reviewer = summary.get(
            "reviewed_by",
            "Unknown",
        )

        pdf.ln(3)

        pdf.multi_cell(
            0,
            7,
            text=f"Approved by: {reviewer}",
        )

    pdf.ln(4)

    pdf.set_font(
        "Helvetica",
        size=9,
    )

    pdf.multi_cell(
        0,
        6,
        text=(
            "SHAP explanations describe model behavior. "
            "They do not establish that a SIM committed fraud."
        ),
    )

    return bytes(pdf.output())


# =========================================================
# DASHBOARD HEADER
# =========================================================

st.set_page_config(
    page_title="Voyager alerts",
    layout="wide",
)

st.title("SIM-box alerts")


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    upload = st.file_uploader(
        "Score a feature table (CSV)",
        type="csv",
    )

    if upload and st.button("Score SIMs"):
        table = pd.read_csv(
            upload,
            dtype={
                "run_id": str,
                "sim_id": str,
            },
        )

        skip = set(KEYS) | {
            "fraud_label",
            "is_fraud",
            "split",
            "first_activity",
            "run_end",
            "observed_hours",
            "is_window_complete",
            "seen_in_train",
        }

        features = [
            column
            for column in table.columns
            if column not in skip
        ]

        rows = []

        records = (
            table.astype(object)
            .where(table.notna(), None)
            .to_dict("records")
        )

        for record in records:
            row = {
                key: record[key]
                for key in KEYS
                if key in record
            }

            row["features"] = {
                column: record[column]
                for column in features
            }

            rows.append(row)

        result = call(
            "POST",
            "/predict",
            json={"rows": rows},
        )

        found = sum(
            prediction["is_alert"]
            for prediction in result["predictions"]
        )

        st.success(
            f"{found} alerts from {len(rows)} rows "
            f"({result['model_name']})"
        )

    calls_file = st.file_uploader(
        "Call records for network view (CSV)",
        type="csv",
    )


# =========================================================
# LOAD ALERTS
# =========================================================

alerts = call("GET", "/alerts")

if not alerts:
    st.info(
        "No alerts yet. Upload a feature table "
        "in the sidebar to score SIMs."
    )
    st.stop()


# =========================================================
# ALERT TABLE
# =========================================================

table = pd.DataFrame(alerts)

display_table = table.drop(
    columns=[
        "reasons",
        "explanation",
        "summary",
    ],
    errors="ignore",
)

st.dataframe(
    display_table,
    hide_index=True,
    width="stretch",
)


# =========================================================
# SELECT ALERT
# =========================================================

by_id = {
    alert["id"]: alert
    for alert in alerts
}

chosen = st.selectbox(
    "Review alert",
    list(by_id),
    format_func=lambda alert_id: (
        f"{by_id[alert_id]['sim_id']} "
        f"(score {by_id[alert_id]['score']:.2f}, "
        f"{by_id[alert_id]['status']})"
    ),
)

alert = by_id[chosen]


# =========================================================
# FRAUD REVIEW
# =========================================================

st.subheader("Fraud alert review")

confirm, dismiss, report = st.columns(3)

for column, label, status in [
    (confirm, "Confirm fraud", "confirmed"),
    (dismiss, "Dismiss", "dismissed"),
]:
    if column.button(label):
        call(
            "PATCH",
            f"/alerts/{chosen}",
            json={"status": status},
        )

        st.rerun()

report.download_button(
    "Download PDF",
    pdf_report(alert),
    f"alert_{chosen}.pdf",
    "application/pdf",
)

st.caption(
    "Confirming or dismissing a fraud alert is "
    "separate from approving its case summary."
)


# =========================================================
# SHAP EXPLANATIONS
# =========================================================

st.subheader("Why it was flagged")

reasons = alert.get("reasons") or []

explanation = alert.get("explanation")

if reasons:
    st.write(
        "**Top factors increasing the model's "
        "fraud prediction:**"
    )

    for reason in reasons:
        st.markdown(f"- {reason}")

    st.caption(
        "SHAP explanations describe how features "
        "influenced the model's prediction. "
        "They do not prove fraud."
    )

    if explanation is not None:
        with st.expander(
            "View detailed SHAP evidence"
        ):
            st.json(explanation)

else:
    st.caption(
        "No SHAP explanation is available for this "
        "alert. Real XGBoost explanations require "
        "the final model and training-only background."
    )


# =========================================================
# CASE SUMMARY
# =========================================================

st.subheader("Case summary")

summary = alert.get("summary")

summary_url = f"/alerts/{chosen}/summary"


# ---------------------------------------------------------
# GENERATE SUMMARY
# ---------------------------------------------------------

if summary is None:

    if explanation is None:
        st.caption(
            "A case summary cannot be generated until "
            "verified SHAP evidence is available."
        )

    else:
        st.caption(
            "Generate an evidence-based case summary "
            "for this alert."
        )

        offline_col, ai_col = st.columns(2)

        if offline_col.button(
            "Generate case summary",
            key=f"generate_offline_{chosen}",
        ):
            call(
                "POST",
                summary_url,
                json={"use_llm": False},
                timeout=120,
            )

            st.rerun()

        if ai_col.button(
            "Generate AI-assisted summary",
            key=f"generate_ai_{chosen}",
        ):
            call(
                "POST",
                summary_url,
                json={"use_llm": True},
                timeout=120,
            )

            st.rerun()

        st.caption(
            "AI-assisted generation uses OpenRouter "
            "when configured. If it fails, the backend "
            "uses a verified deterministic fallback."
        )


# ---------------------------------------------------------
# DISPLAY SAVED SUMMARY
# ---------------------------------------------------------

else:

    status = summary.get(
        "review_status",
        "unknown",
    )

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

    else:
        st.warning(
            f"Unexpected summary status: {status}"
        )

    st.write(
        summary.get("summary_text", "")
    )

    st.caption(
        f"Generation method: {method}"
    )

    warning = summary.get(
        "generation_warning"
    )

    if warning:
        st.warning(warning)

    # -----------------------------------------------------
    # SUMMARY REVIEW CONTROLS
    # -----------------------------------------------------

    if status == "pending_review":

        st.markdown("**Analyst summary review**")

        reviewer = st.text_input(
            "Reviewer name",
            key=f"reviewer_{chosen}",
        )

        notes = st.text_area(
            "Review notes (required for rejection)",
            key=f"review_notes_{chosen}",
        )

        approve_col, reject_col = st.columns(2)

        if approve_col.button(
            "Approve summary",
            key=f"approve_summary_{chosen}",
        ):

            if not reviewer.strip():
                st.error(
                    "Enter a reviewer name before approval."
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
                    "Enter a reviewer name before rejection."
                )

            elif not notes.strip():
                st.error(
                    "Rejection requires review notes."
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
    # DISPLAY REVIEW DETAILS
    # -----------------------------------------------------

    elif status in {"approved", "rejected"}:

        reviewer = summary.get(
            "reviewed_by",
            "Unknown",
        )

        reviewed_at = summary.get(
            "reviewed_at",
            "Unknown",
        )

        st.caption(
            f"Reviewed by: {reviewer}"
        )

        st.caption(
            f"Reviewed at: {reviewed_at}"
        )

        if summary.get("review_notes"):
            st.write(
                "**Review notes:**",
                summary["review_notes"],
            )

        st.caption(
            "The summary review does not change "
            "the fraud alert's classification."
        )


# =========================================================
# CALL NETWORK
# =========================================================

st.subheader("Call network")

source = (
    calls_file
    if calls_file is not None
    else CALLS_PATH
)

if source is None:
    st.caption(
        "Upload call records in the sidebar "
        "to see this SIM's contacts."
    )

else:
    calls = load_calls(source)

    run_calls = calls[
        calls["run_id"]
        == str(alert["run_id"])
    ]

    if run_calls.empty:
        st.caption(
            f"No call records for run "
            f"{alert['run_id']} "
            f"in the call records file."
        )

    else:
        try:
            network = build_call_network(
                run_calls,
                alert["sim_id"],
                window_hours=int(
                    alert["window_hours"]
                ),
            )

        except (KeyError, ValueError) as error:
            st.caption(
                f"No call network for this SIM: {error}"
            )

        else:
            share = network["callback_share"]

            shown = (
                ""
                if network["contacts_shown"]
                == network["contacts"]
                else (
                    " Showing the "
                    f"{network['contacts_shown']} "
                    "contacts with the most calls."
                )
            )

            st.caption(
                f"First {network['window_hours']} h "
                "after the SIM's first activity, "
                "voice calls only: "
                f"called {network['out_contacts']} numbers, "
                f"called by {network['in_contacts']} numbers, "
                "callback share "
                f"{'none' if share is None else f'{share:.0%}'}."
                f"{shown}"
            )

            st.graphviz_chart(
                network_to_dot(network)
            )

            st.caption(
                "Orange: this SIM. "
                "Grey: the SIM called them. "
                "White box: they called the SIM. "
                "Green: both called each other. "
                "Numbers on arrows are calls. "
                "Thin grey arrows are calls between contacts."
            )

            with st.expander(
                "Network data (JSON)"
            ):
                st.json(network)