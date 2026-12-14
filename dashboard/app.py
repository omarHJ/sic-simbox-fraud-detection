import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st
from fpdf import FPDF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets "streamlit run dashboard/app.py" import src
from dashboard.scoring import score_table  # noqa: E402
from src.features.call_network import build_call_network, network_to_dot  # noqa: E402
from src.evaluation.case_summary import FEATURE_LABELS, format_feature_value  # noqa: E402

API = os.getenv("API_URL", "http://localhost:8000")
# Optional CSV of call records for the network view, used when nothing is uploaded
# (columns run_id, caller_id, callee_id, timestamp, and optionally CDR_type and duration_seconds).
CALLS_PATH = os.getenv("CALLS_PATH")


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



STATUS_LABELS = {"open": "🟠 Open", "confirmed": "🔴 Fraud", "dismissed": "⚪ Dismissed"}
BADGES = {"open": ":orange-badge[Open]", "confirmed": ":red-badge[Confirmed fraud]", "dismissed": ":gray-badge[Dismissed]"}

NEXT_STEPS = {
    "open": (
        "**What to do next**\n\n"
        "1. Read **Why flagged**: the features that raised this SIM's risk.\n"
        "2. Check **Call network**: a SIM box calls many numbers, and few of them call back.\n"
        "3. Decide: **Confirm fraud** or **Dismiss**. Then write a case summary and download the PDF."
    ),
    "confirmed": (
        "**Confirmed as fraud.** Next: generate a **Case summary**, approve it, "
        "then **Download PDF** for the blocking team."
    ),
    "dismissed": "**Dismissed as not fraud.** Nothing more to do. Use **Reopen** if this was a mistake.",
}


def label(feature):
    return FEATURE_LABELS.get(feature, feature).capitalize()


def contribution_table(explanation, top=8):
    """The features that moved this SIM's score most, largest first."""
    rows = explanation["feature_contributions"][:top]
    return pd.DataFrame({
        "feature": [label(r["feature"]) for r in rows],
        "value": [format_feature_value(r["feature"], r["value"]) for r in rows],
        "effect on score": ["raises risk" if r["shap_value"] > 0 else "lowers risk" if r["shap_value"] < 0 else "none"
                            for r in rows],
        "SHAP (log-odds)": [round(r["shap_value"], 3) for r in rows],
    })


def set_status(alert, status, message):
    call("PATCH", f"/alerts/{alert['id']}", json={"status": status})
    st.session_state["flash"] = message
    st.rerun()


# ---------------------------------------------------------
# PAGE AND SIDEBAR
# ---------------------------------------------------------

st.set_page_config(page_title="Voyager alerts", layout="wide")
if "flash" in st.session_state:
    st.toast(st.session_state.pop("flash"))

with st.sidebar:
    st.header("Setup")
    upload = st.file_uploader("Step 1: feature table to score (CSV)", type="csv")
    if upload and st.button("Score SIMs", type="primary"):
        table = pd.read_csv(upload, dtype={"run_id": str, "sim_id": str})
        with st.spinner("Scoring SIMs..."):
            found, total, names = score_table(table, lambda rows: call("POST", "/predict", json={"rows": rows}))
        st.success(f"{found} alerts from {total} rows ({', '.join(sorted(names))})")
    calls_file = st.file_uploader("Step 2 (optional): call records for the network view (CSV)", type="csv")

    st.header("Filters")
    show = st.radio("Status", ["Open", "All", "Confirmed", "Dismissed"], horizontal=True)
    window = st.radio("Window", ["All", "1 h", "6 h", "24 h"], horizontal=True)

st.title("SIM-box alerts")
st.caption("Highest risk first. Click an alert in the queue to open its case.")

alerts = call("GET", "/alerts")
if not alerts:
    st.info("No alerts yet. Use **Step 1** in the sidebar to upload a feature table and score the SIMs.")
    st.stop()

# ---------------------------------------------------------
# SUMMARY NUMBERS
# ---------------------------------------------------------

open_alerts = [a for a in alerts if a["status"] == "open"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Open alerts to review", len(open_alerts))
k2.metric("Confirmed fraud", sum(a["status"] == "confirmed" for a in alerts))
k3.metric("Dismissed", sum(a["status"] == "dismissed" for a in alerts))
k4.metric("Highest open risk", f"{max(a['score'] for a in open_alerts):.3f}" if open_alerts else "none")

# ---------------------------------------------------------
# ALERT QUEUE
# ---------------------------------------------------------

shown = [a for a in alerts
         if (show == "All" or a["status"] == show.lower())
         and (window == "All" or a["window_hours"] == int(window.split()[0]))]

queue_col, case_col = st.columns([11, 10], gap="medium")

with queue_col:
    st.subheader(f"Alert queue ({len(shown)})")
    if not shown:
        st.success("No alerts match these filters. All done here!")
        st.stop()
    table = pd.DataFrame(shown).drop(columns=["explanation", "summary"], errors="ignore")
    table.insert(0, "rank", range(1, len(table) + 1))
    table["status"] = table["status"].map(lambda s: STATUS_LABELS.get(s, s))
    if "reasons" in table:
        table["top_reason"] = table["reasons"].map(lambda r: r[0] if isinstance(r, list) and r else "")
        table["reasons"] = table["reasons"].map(lambda r: "; ".join(r) if isinstance(r, list) else "")
    columns = ["rank", "sim_id", "window_hours", "score", "top_reason"]
    if show != "Open":                       # every row is open otherwise
        columns.insert(4, "status")
    if table["run_id"].nunique() > 1:
        columns.insert(1, "run_id")
    picked = st.dataframe(
        table, hide_index=True, width="stretch", height=min(38 + 35 * len(table), 600),
        column_order=columns, on_select="rerun", selection_mode="single-row", key="queue",
        column_config={
            "rank": st.column_config.NumberColumn("#", width=32),
            "run_id": st.column_config.TextColumn("Run", width=120),
            "sim_id": st.column_config.TextColumn("SIM", width=95),
            "window_hours": st.column_config.NumberColumn("Window", format="%d h", width=60),
            "score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=1, format="%.3f", width=80),
            "status": st.column_config.TextColumn("Status", width=90),
            "top_reason": st.column_config.TextColumn("Top reason", width="large"),
        },
    )
    rows = picked.selection.rows if picked else []
    alert = shown[rows[0]] if rows and rows[0] < len(shown) else shown[0]
    chosen = alert["id"]

# ---------------------------------------------------------
# CASE PANEL
# ---------------------------------------------------------

explanation = alert.get("explanation")

with case_col:
    st.subheader(f"Case: SIM {alert['sim_id']} {BADGES.get(alert['status'], '')}")
    st.caption(f"Run {alert['run_id']} · first {alert['window_hours']} h of activity · model {alert['model_name']}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Risk score", f"{alert['score']:.3f}")
    m2.metric("Alert threshold", f"{explanation['threshold']:.3f}" if explanation else "n/a")
    m3.metric("Window", f"{alert['window_hours']} h")

    st.info(NEXT_STEPS.get(alert["status"], ""))

    if alert["status"] == "open":
        a1, a2, a3 = st.columns(3)
        if a1.button("Confirm fraud", type="primary", width="stretch"):
            set_status(alert, "confirmed", f"SIM {alert['sim_id']} confirmed as fraud.")
        if a2.button("Dismiss", width="stretch"):
            set_status(alert, "dismissed", f"SIM {alert['sim_id']} dismissed.")
    else:
        a1, a3 = st.columns([2, 1])
        if a1.button("Reopen (undo decision)", width="stretch"):
            set_status(alert, "open", f"SIM {alert['sim_id']} reopened.")
    a3.download_button("Download PDF", pdf_report(alert), f"alert_{chosen}.pdf", "application/pdf", width="stretch")

    why_tab, network_tab, summary_tab = st.tabs(["Why flagged", "Call network", "Case summary"])

# ---------------------------------------------------------
# WHY FLAGGED
# ---------------------------------------------------------

with why_tab:
    if not explanation:
        st.caption("No explanation for this alert. The model in use does not provide SHAP values.")
    else:
        st.markdown("**Top reasons**")
        for reason in alert.get("reasons") or []:
            st.markdown(f"- {reason}")
        shap_table = contribution_table(explanation)
        bars = shap_table.rename(columns={"SHAP (log-odds)": "shap"})
        st.altair_chart(
            alt.Chart(bars, height=260).mark_bar().encode(
                x=alt.X("shap:Q", title="Effect on risk (SHAP, log-odds)"),
                y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),  # biggest effect first
                color=alt.condition("datum.shap > 0", alt.value("#f47230"), alt.value("#8a8a8a")),
                tooltip=["feature", "value", "shap"],
            ),
            width="stretch",
        )
        st.caption(
            f"Score {explanation['fraud_score']:.3f}, alert threshold {explanation['threshold']:.3f} "
            f"({explanation['model_name']}, {explanation['window_hours']} h window). "
            "Orange bars raise the risk, grey bars lower it. "
            "They explain the model; they do not prove fraud."
        )
        with st.expander("Feature values"):
            st.dataframe(shap_table, hide_index=True, width="stretch")

# ---------------------------------------------------------
# CALL NETWORK
# ---------------------------------------------------------

with network_tab:
    source = calls_file if calls_file is not None else CALLS_PATH
    if source is None:
        st.caption("Upload call records in the sidebar (Step 2) to see this SIM's contacts.")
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
                n1, n2, n3 = st.columns(3)
                n1.metric("Numbers it called", network["out_contacts"])
                n2.metric("Numbers that called it", network["in_contacts"])
                n3.metric("Callback share", "none" if share is None else f"{share:.0%}")
                more = "" if network["contacts_shown"] == network["contacts"] else (
                    f" Showing the {network['contacts_shown']} contacts with the most calls."
                )
                st.caption(
                    f"First {network['window_hours']} h after the SIM's first activity, voice calls only: "
                    f"called {network['out_contacts']} numbers, called by {network['in_contacts']}, "
                    f"callback share {'none' if share is None else f'{share:.0%}'}.{more}"
                )
                st.graphviz_chart(network_to_dot(network))
                st.caption(
                    "Orange: this SIM. Grey: the SIM called them. White box: they called the SIM. "
                    "Green: both called each other. Numbers on arrows are calls. "
                    "Thin grey arrows are calls between contacts."
                )
                with st.expander("Network data (JSON)"):
                    st.json(network)

# ---------------------------------------------------------
# CASE SUMMARY GENERATION AND ANALYST REVIEW
# ---------------------------------------------------------

with summary_tab:
    summary = alert.get("summary")
    summary_url = f"/alerts/{chosen}/summary"

    if summary is None:
        if not explanation:
            st.caption("A case summary requires a saved SHAP explanation.")
        else:
            st.caption("Write a short case summary from this alert's evidence. You review it before it goes in the PDF.")
            offline_col, ai_col = st.columns(2)
            if offline_col.button("Generate case summary", key=f"generate_summary_{chosen}", width="stretch"):
                call("POST", summary_url, json={"use_llm": False})
                st.rerun()
            if ai_col.button("Generate AI-assisted summary", key=f"generate_ai_summary_{chosen}", width="stretch"):
                with st.spinner("Asking the language model..."):
                    call("POST", summary_url, json={"use_llm": True}, timeout=120)
                st.rerun()
            st.caption(
                "AI-assisted generation uses OpenRouter. "
                "If the LLM fails, the backend uses a verified deterministic fallback."
            )
    else:
        status = summary.get("review_status", "unknown")
        if status == "pending_review":
            st.info("This summary is awaiting analyst approval.")
        elif status == "approved":
            st.success("This case summary has been approved. It is included in the PDF.")
        elif status == "rejected":
            st.warning("This case summary was rejected.")

        with st.container(border=True):
            st.write(summary.get("summary_text", ""))
        st.caption(f"Generation method: {summary.get('generation_method', 'unknown')}")
        if summary.get("generation_warning"):
            st.warning(summary["generation_warning"])

        if status == "pending_review":
            st.markdown("**Analyst summary review**")
            reviewer = st.text_input("Reviewer name", key=f"summary_reviewer_{chosen}")
            notes = st.text_area("Review notes (required for rejection)", key=f"summary_notes_{chosen}")
            approve_col, reject_col = st.columns(2)

            if approve_col.button("Approve summary", key=f"approve_summary_{chosen}", width="stretch"):
                if not reviewer.strip():
                    st.error("Please enter your name.")
                else:
                    call("PATCH", summary_url, json={
                        "decision": "approved", "reviewer": reviewer.strip(), "notes": notes.strip() or None})
                    st.rerun()

            if reject_col.button("Reject summary", key=f"reject_summary_{chosen}", width="stretch"):
                if not reviewer.strip():
                    st.error("Please enter your name.")
                elif not notes.strip():
                    st.error("Please enter a reason for rejection.")
                else:
                    call("PATCH", summary_url, json={
                        "decision": "rejected", "reviewer": reviewer.strip(), "notes": notes.strip()})
                    st.rerun()

        elif status in ("approved", "rejected"):
            st.caption(f"Reviewed by: {summary.get('reviewed_by', 'Unknown')}")
            if summary.get("review_notes"):
                st.write("**Review notes:**", summary["review_notes"])
            st.caption("Summary approval is separate from confirming whether the SIM committed fraud.")
