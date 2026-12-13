import pandas as pd

from dashboard.scoring import score_table, table_to_rows


def test_labels_and_bookkeeping_columns_are_not_sent_as_features():
    table = pd.DataFrame({"run_id": ["r"], "sim_id": ["s"], "window_hours": [6], "out_contacts": [4.0],
                          "callback_share": [None], "is_fraud": [1], "seen_in_train": [False]})
    row = table_to_rows(table)[0]
    assert row["window_hours"] == 6
    assert row["features"] == {"out_contacts": 4.0, "callback_share": None}


def test_a_large_table_is_sent_in_batches():
    table = pd.DataFrame({"run_id": "r", "sim_id": [str(i) for i in range(12001)], "window_hours": 24,
                          "out_contacts": 1.0})
    sizes = []

    def post(rows):
        sizes.append(len(rows))
        return {"model_name": "xgboost", "predictions": [{"is_alert": i % 1000 == 0} for i in range(len(rows))]}

    found, total, names = score_table(table, post)
    assert sizes == [5000, 5000, 2001] and total == 12001
    assert found == 5 + 5 + 3 and names == {"xgboost"}
