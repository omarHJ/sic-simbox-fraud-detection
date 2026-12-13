"""Replay one FraudZen run like live traffic and send SIMs to the API as soon as they can be scored.

A simulated clock moves through the run, one step at a time (60 minutes by default).
At each step only the call records up to that moment are known. A SIM is scored for a window
(1, 6 or 24 h) as soon as that window after its first activity has passed. At the end of the
run, SIMs whose 24-hour window is still open are scored with what was seen ("end of day"),
like in the feature files. Labels are never sent to the API.

Example (API running on port 8000):
    python -m src.utils.live_replay --run-dir "D:/FraudZen_Cdrs/all_naive/all_naive_3%_50sims"

Add --dry-run to build the rows without an API, and --show-truth to print at the end how
many alerts are real SIM-box cards (read from the run's fraudulentUsers.txt).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable, Iterator, Optional

import pandas as pd

from src.data.extract import extract_fraudzen_scenario, load_fraud_users
from src.data.split import cap_run_duration_hours
from src.features.build_features import add_window_metadata, build_features
from src.features.sim_graph_features import LOCAL_PREFIX

WINDOWS = (1, 6, 24)
RUN_HOURS = 24
BATCH = 5000          # the API takes at most 10,000 rows per request
NOT_FEATURES = {"run_id", "sim_id", "window_hours", "first_activity", "run_end", "observed_hours",
                "is_window_complete", "is_fraud"}


def replay_steps(
    records: pd.DataFrame,
    step_minutes: float = 60,
    windows=WINDOWS,
    run_hours: int = RUN_HOURS,
) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
    """Yield (clock, rows that became ready at this step), using only the records seen so far."""
    work = records.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
    work = cap_run_duration_hours(work.dropna(subset=["timestamp"]), max_hours=float(run_hours))
    work = work.sort_values("timestamp", kind="mergesort")
    start, end = work["timestamp"].min(), work["timestamp"].max()

    done: set[tuple[str, int]] = set()
    clock = start
    while True:
        clock = min(clock + pd.Timedelta(minutes=step_minutes), end)
        final = clock >= end
        seen = work[work["timestamp"] <= clock]
        features = build_features(seen, windows_hours=windows, local_prefix=LOCAL_PREFIX, run_hours=run_hours)
        features = add_window_metadata(features, seen, run_hours=run_hours, local_prefix=LOCAL_PREFIX)
        # A window is ready once the clock has passed it; at the end, open 24 h windows are scored too.
        passed = features["first_activity"] + pd.to_timedelta(features["window_hours"].astype(float), unit="h")
        ready = passed <= clock
        if final:
            ready |= features["window_hours"] == max(windows)
        keys = list(zip(features["sim_id"], features["window_hours"]))
        new = ready & pd.Series([k not in done for k in keys], index=features.index)
        done.update(k for k, is_new in zip(keys, new) if is_new)
        yield clock, features[new].reset_index(drop=True)
        if final:
            return


def to_api_rows(features: pd.DataFrame) -> list[dict]:
    """Rows in the API's format. Bookkeeping columns and labels are left out."""
    cols = [c for c in features.columns if c not in NOT_FEATURES]
    rows = []
    for record in features.astype(object).where(features.notna(), None).to_dict("records"):
        rows.append({
            "run_id": str(record["run_id"]),
            "sim_id": str(record["sim_id"]),
            "window_hours": int(record["window_hours"]),
            "observation_day": 1,
            "features": {c: (None if record[c] is None else float(record[c])) for c in cols},
        })
    return rows


def replay(
    records: pd.DataFrame,
    post: Optional[Callable[[list[dict]], dict]],
    step_minutes: float = 60,
    pause_seconds: float = 0,
    log: Callable[[str], None] = print,
) -> list[dict]:
    """Run the replay. post(rows) sends rows to the API; None means a dry run. Returns all alerts."""
    alerts = []
    start = None
    for clock, ready in replay_steps(records, step_minutes=step_minutes):
        start = start or clock - pd.Timedelta(minutes=step_minutes)
        hour = (clock - start).total_seconds() / 3600
        if ready.empty:
            continue
        rows = to_api_rows(ready)
        counts = ready["window_hours"].value_counts().sort_index()
        found = []
        if post is not None:
            for begin in range(0, len(rows), BATCH):
                result = post(rows[begin:begin + BATCH])
                found += [p for p in result["predictions"] if p["is_alert"]]
        alerts += found
        sent = ", ".join(f"{n} at {h} h" for h, n in counts.items())
        log(f"hour {hour:5.1f}: scored {sent}" + ("" if post is None else f" -> {len(found)} new alerts"))
        if pause_seconds:
            time.sleep(pause_seconds)
    return alerts


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay one FraudZen run like live traffic into the API.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Folder of one run, with Op_1_CDRTrace.txt")
    parser.add_argument("--run-id", default=None, help="Defaults to <family>/<run>, as in the feature files")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--step-minutes", type=float, default=60)
    parser.add_argument("--pause", type=float, default=0, help="Real seconds to wait after each step")
    parser.add_argument("--dry-run", action="store_true", help="Build the rows but do not call the API")
    parser.add_argument("--show-truth", action="store_true", help="At the end, say how many alerts are real cards")
    args = parser.parse_args()

    run_id = args.run_id or f"{args.run_dir.parent.name}/{args.run_dir.name}"
    records = extract_fraudzen_scenario(args.run_dir, run_id=run_id)
    records = records.drop(columns=["is_fraud"], errors="ignore")      # labels never reach the features

    post = None
    if not args.dry_run:
        import requests

        def post(rows):
            response = requests.post(f"{args.api_url}/predict", json={"rows": rows}, timeout=300)
            response.raise_for_status()
            return response.json()

    alerts = replay(records, post, step_minutes=args.step_minutes, pause_seconds=args.pause)
    print(f"Done: {len(alerts)} alerts for run {run_id}.")
    if args.show_truth and alerts:
        fraud = load_fraud_users(args.run_dir / "fraudulentUsers.txt")
        real = sum(a["sim_id"] in fraud for a in alerts)
        print(f"{real} of {len(alerts)} alerts are real SIM-box cards ({len(fraud)} cards in this run).")


if __name__ == "__main__":
    main()
