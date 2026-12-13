import numpy as np
import pandas as pd

from src.features.build_features import add_window_metadata, build_features
from src.features.sim_graph_features import LOCAL_PREFIX
from src.utils.live_replay import replay, replay_steps, to_api_rows

T0 = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
A, B, OTHER = "244005100001", "244005100002", "33612345678"   # OTHER is a foreign number


def _records():
    def call(caller, callee, minutes):
        return {"run_id": "run_1", "caller_id": caller, "callee_id": callee, "timestamp": T0 + pd.Timedelta(minutes=minutes),
                "duration_seconds": 30, "cell_id": "cell_1", "CDR_type": "MOC"}
    return pd.DataFrame([
        call(A, OTHER, 0),            # A starts at hour 0
        call(A, OTHER, 30),
        call(OTHER, A, 200),
        call(B, OTHER, 10 * 60),      # B starts at hour 10
        call(B, OTHER, 10 * 60 + 5),
        call(A, OTHER, 20 * 60),
        call(OTHER, B, 23 * 60),      # the run ends at hour 23
    ])


def _steps():
    return [(clock, ready) for clock, ready in replay_steps(_records(), step_minutes=60)]


def test_a_window_is_scored_once_and_only_after_it_has_passed():
    seen = {}
    for clock, ready in _steps():
        for sim, hours in zip(ready["sim_id"], ready["window_hours"]):
            assert (sim, hours) not in seen
            seen[(sim, hours)] = (clock - T0).total_seconds() / 3600
    assert seen[(A, 1)] == 1 and seen[(A, 6)] == 6
    assert seen[(B, 1)] == 11 and seen[(B, 6)] == 16
    assert seen[(A, 24)] == 23 and seen[(B, 24)] == 23      # open 24 h windows are scored at the end


def test_live_features_equal_the_features_built_from_the_whole_run():
    records = _records()
    full = add_window_metadata(build_features(records, local_prefix=LOCAL_PREFIX), records, local_prefix=LOCAL_PREFIX)
    live = pd.concat([ready for _, ready in _steps()], ignore_index=True)
    merged = live.merge(full, on=["sim_id", "window_hours"], suffixes=("_live", "_full"))
    assert len(merged) == len(live) == 6
    for col in ["call_count", "out_calls", "in_calls", "contacts", "callback_share", "mean_inter_call_sec"]:
        assert np.allclose(merged[f"{col}_live"].astype(float), merged[f"{col}_full"].astype(float), equal_nan=True), col


def test_rows_sent_to_the_api_have_no_labels_or_bookkeeping():
    ready = pd.concat([r for _, r in _steps()], ignore_index=True).assign(is_fraud=1)
    row = to_api_rows(ready)[0]
    assert set(row) == {"run_id", "sim_id", "window_hours", "observation_day", "features"}
    assert not {"is_fraud", "first_activity", "run_end", "is_window_complete"} & set(row["features"])
    assert all(v is None or isinstance(v, float) for v in row["features"].values())


def test_replay_posts_each_ready_step_and_collects_alerts():
    sent, lines = [], []

    def post(rows):
        sent.append(len(rows))
        return {"model_name": "xgboost", "predictions": [{**r, "is_alert": r["sim_id"] == A} for r in rows]}

    alerts = replay(_records(), post, log=lines.append)
    assert sum(sent) == 6 and len(alerts) == 3 and {a["sim_id"] for a in alerts} == {A}
    assert lines[0].startswith("hour   1.0: scored 1 at 1 h")


def test_dry_run_calls_no_api():
    lines = []
    assert replay(_records(), None, log=lines.append) == []
    assert lines and "alerts" not in lines[0]
