import json
import os

import psycopg
from psycopg.rows import dict_row

KEYS = ("run_id", "sim_id", "window_hours", "observation_day")
COLS = KEYS + ("score", "model_name", "explanation")
_memory: list[dict] = []


def _url():
    return os.getenv("DATABASE_URL")


def _query(sql, params=()):
    with psycopg.connect(_url(), row_factory=dict_row) as conn:
        cur = conn.execute(sql, params)
        return cur.fetchall() if cur.description else []


def init_db():
    if _url():
        _query("""CREATE TABLE IF NOT EXISTS alerts (
            id SERIAL PRIMARY KEY, run_id TEXT, sim_id TEXT,
            window_hours INT, observation_day INT,
            score DOUBLE PRECISION, model_name TEXT,
            status TEXT NOT NULL DEFAULT 'open',
            UNIQUE (run_id, sim_id, window_hours, observation_day))""")
        _query("ALTER TABLE alerts ADD COLUMN IF NOT EXISTS explanation TEXT")


def save_alert(alert: dict):
    """Insert or rescore an alert. The analyst's decision is never overwritten."""
    alert = {**alert, "explanation": alert.get("explanation")}
    if _url():
        values = [json.dumps(alert[c]) if c == "explanation" and alert[c] is not None else alert[c] for c in COLS]
        _query(
            f"INSERT INTO alerts ({','.join(COLS)}) VALUES ({','.join(['%s'] * len(COLS))}) "
            f"ON CONFLICT ({','.join(KEYS)}) DO UPDATE "
            "SET score = EXCLUDED.score, model_name = EXCLUDED.model_name, explanation = EXCLUDED.explanation",
            values,
        )
        return
    for row in _memory:
        if all(row[k] == alert[k] for k in KEYS):
            row.update({c: alert[c] for c in COLS})
            return
    _memory.append({**{c: alert[c] for c in COLS}, "id": len(_memory) + 1, "status": "open"})


def list_alerts():
    if _url():
        rows = _query("SELECT * FROM alerts ORDER BY score DESC")
        return [{**r, "explanation": json.loads(r["explanation"]) if r.get("explanation") else None} for r in rows]
    return sorted(_memory, key=lambda r: -r["score"])


def set_status(alert_id: int, status: str) -> bool:
    if _url():
        return bool(_query("UPDATE alerts SET status=%s WHERE id=%s RETURNING id", (status, alert_id)))
    for row in _memory:
        if row["id"] == alert_id:
            row["status"] = status
            return True
    return False
