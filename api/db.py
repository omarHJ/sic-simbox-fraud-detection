"""Database helpers for alerts, SHAP evidence, and case summaries."""

import os

from copy import deepcopy

import psycopg

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


KEYS = (
    "run_id",
    "sim_id",
    "window_hours",
    "observation_day",
)

COLS = KEYS + (
    "score",
    "model_name",
)

_memory: list[dict] = []


# =========================================================
# DATABASE CONNECTION
# =========================================================

def _url():
    return os.getenv("DATABASE_URL")


def _query(sql, params=()):
    with psycopg.connect(
        _url(),
        row_factory=dict_row,
    ) as conn:
        cursor = conn.execute(sql, params)

        return (
            cursor.fetchall()
            if cursor.description
            else []
        )


# =========================================================
# INITIALIZATION
# =========================================================

def init_db():
    if not _url():
        return

    _query("""
        CREATE TABLE IF NOT EXISTS alerts (
            id SERIAL PRIMARY KEY,
            run_id TEXT,
            sim_id TEXT,
            window_hours INT,
            observation_day INT,
            score DOUBLE PRECISION,
            model_name TEXT,
            status TEXT NOT NULL DEFAULT 'open',
            reasons JSONB NOT NULL DEFAULT '[]'::jsonb,
            explanation JSONB,
            summary JSONB,
            UNIQUE (
                run_id,
                sim_id,
                window_hours,
                observation_day
            )
        )
    """)

    # Migrate databases created before XAI integration.

    _query("""
        ALTER TABLE alerts
        ADD COLUMN IF NOT EXISTS reasons
        JSONB NOT NULL DEFAULT '[]'::jsonb
    """)

    _query("""
        ALTER TABLE alerts
        ADD COLUMN IF NOT EXISTS explanation
        JSONB
    """)

    _query("""
        ALTER TABLE alerts
        ADD COLUMN IF NOT EXISTS summary
        JSONB
    """)


# =========================================================
# SAVE ALERT
# =========================================================

def save_alert(alert: dict):
    """
    Save or update an alert.

    Preserve the fraud-review status.

    Invalidate an old case summary if the prediction,
    model, or SHAP explanation changes.
    """

    reasons = alert.get("reasons", [])
    explanation = alert.get("explanation")

    if _url():
        columns = COLS + (
            "reasons",
            "explanation",
        )

        placeholders = ",".join(
            ["%s"] * len(columns)
        )

        names = ",".join(columns)

        _query(
            f"""
            INSERT INTO alerts ({names})
            VALUES ({placeholders})
            ON CONFLICT (
                run_id,
                sim_id,
                window_hours,
                observation_day
            )
            DO UPDATE SET
                summary = CASE
                    WHEN alerts.score
                         IS DISTINCT FROM EXCLUDED.score
                      OR alerts.model_name
                         IS DISTINCT FROM EXCLUDED.model_name
                      OR alerts.explanation
                         IS DISTINCT FROM EXCLUDED.explanation
                    THEN NULL
                    ELSE alerts.summary
                END,
                score = EXCLUDED.score,
                model_name = EXCLUDED.model_name,
                reasons = EXCLUDED.reasons,
                explanation = EXCLUDED.explanation
            """,
            [
                *[alert[col] for col in COLS],
                Jsonb(reasons),
                (
                    Jsonb(explanation)
                    if explanation is not None
                    else None
                ),
            ],
        )

        return

    for row in _memory:
        if all(
            row[key] == alert[key]
            for key in KEYS
        ):
            changed = (
                row["score"] != alert["score"]
                or row["model_name"] != alert["model_name"]
                or row.get("explanation") != explanation
            )

            if changed:
                row["summary"] = None

            row.update({
                **{
                    col: alert[col]
                    for col in COLS
                },
                "reasons": deepcopy(reasons),
                "explanation": deepcopy(explanation),
            })

            return

    _memory.append({
        **{
            col: alert[col]
            for col in COLS
        },
        "id": len(_memory) + 1,
        "status": "open",
        "reasons": deepcopy(reasons),
        "explanation": deepcopy(explanation),
        "summary": None,
    })


# =========================================================
# READ ALERTS
# =========================================================

def list_alerts():
    if _url():
        return _query(
            "SELECT * FROM alerts ORDER BY score DESC"
        )

    return sorted(
        _memory,
        key=lambda row: -row["score"],
    )


def get_alert(alert_id: int):
    """Retrieve a single alert by its database ID."""

    if _url():
        rows = _query(
            "SELECT * FROM alerts WHERE id = %s",
            (alert_id,),
        )

        return rows[0] if rows else None

    for row in _memory:
        if row["id"] == alert_id:
            return row

    return None


# =========================================================
# FRAUD REVIEW
# =========================================================

def set_status(
    alert_id: int,
    status: str,
) -> bool:
    if _url():
        return bool(
            _query(
                """
                UPDATE alerts
                SET status = %s
                WHERE id = %s
                RETURNING id
                """,
                (status, alert_id),
            )
        )

    for row in _memory:
        if row["id"] == alert_id:
            row["status"] = status
            return True

    return False


# =========================================================
# SAVE CASE SUMMARY
# =========================================================

def save_summary_if_absent(
    alert_id: int,
    summary: dict,
) -> bool:
    """
    Save a generated summary only if none exists.

    This prevents repeated generation requests from
    overwriting an existing draft or approved summary.

    Returns True when saved.
    """

    if _url():
        return bool(
            _query(
                """
                UPDATE alerts
                SET summary = %s
                WHERE id = %s
                  AND summary IS NULL
                RETURNING id
                """,
                (
                    Jsonb(summary),
                    alert_id,
                ),
            )
        )

    alert = get_alert(alert_id)

    if alert is None:
        return False

    if alert.get("summary") is not None:
        return False

    alert["summary"] = deepcopy(summary)

    return True


# =========================================================
# SAVE SUMMARY REVIEW
# =========================================================

def save_reviewed_summary(
    alert_id: int,
    reviewed_summary: dict,
) -> bool:
    """
    Persist an approved or rejected summary.

    Only pending summaries can be updated.

    The underlying fraud-review status is unchanged.
    """

    if reviewed_summary.get("review_status") not in {
        "approved",
        "rejected",
    }:
        raise ValueError(
            "Only approved or rejected summaries "
            "can be saved as reviewed."
        )

    if _url():
        return bool(
            _query(
                """
                UPDATE alerts
                SET summary = %s
                WHERE id = %s
                  AND summary ->> 'review_status'
                      = 'pending_review'
                  AND summary ->> 'summary_id' = %s
                RETURNING id
                """,
                (
                    Jsonb(reviewed_summary),
                    alert_id,
                    reviewed_summary["summary_id"],
                ),
            )
        )

    alert = get_alert(alert_id)

    if alert is None:
        return False

    existing = alert.get("summary")

    if existing is None:
        return False

    if existing.get("review_status") != "pending_review":
        return False

    if (
        existing.get("summary_id")
        != reviewed_summary.get("summary_id")
    ):
        return False

    alert["summary"] = deepcopy(reviewed_summary)

    return True