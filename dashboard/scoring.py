"""Turn an uploaded feature table into API requests."""
import pandas as pd

KEYS = ["run_id", "sim_id", "window_hours", "observation_day"]
NOT_FEATURES = set(KEYS) | {"fraud_label", "is_fraud", "split", "first_activity", "run_end",
                            "observed_hours", "is_window_complete", "seen_in_train"}
BATCH = 5000   # the API takes at most 10,000 rows per request


def table_to_rows(table: pd.DataFrame) -> list[dict]:
    """One API row per table row. Labels and bookkeeping columns are never sent as features."""
    features = [c for c in table.columns if c not in NOT_FEATURES]
    rows = []
    for record in table.astype(object).where(table.notna(), None).to_dict("records"):
        row = {k: record[k] for k in KEYS if k in record}
        row["features"] = {c: record[c] for c in features}
        rows.append(row)
    return rows


def score_table(table: pd.DataFrame, post, batch: int = BATCH):
    """Send the table in batches with post(rows). Returns (alerts, rows sent, model names)."""
    rows = table_to_rows(table)
    found, names = 0, set()
    for start in range(0, len(rows), batch):
        result = post(rows[start:start + batch])
        found += sum(p["is_alert"] for p in result["predictions"])
        names.add(result["model_name"])
    return found, len(rows), names
