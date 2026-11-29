# src/analytics/make_time_splits.py   (Step 27)
# For each space: the earliest 70% of its days with data for training, the next 15% for validation,
# the last 15% for testing. Whole days only, in time order, so the test days always come last.
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage import PROCESSED, connect  # noqa: E402

with connect() as con:
    occ = pd.read_sql("SELECT space_id, ts FROM occupancy WHERE count_true IS NOT NULL", con, parse_dates=["ts"])
days = occ.assign(date=occ["ts"].dt.normalize())[["space_id", "date"]].drop_duplicates().sort_values(["space_id", "date"])

parts = []
for sp, g in days.groupby("space_id"):
    n = len(g)
    n_train, n_val = round(0.70 * n), round(0.15 * n)
    g = g.copy()
    g["split"] = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)
    parts.append(g)
splits = pd.concat(parts)
splits.to_csv(PROCESSED / "time_splits.csv", index=False, date_format="%Y-%m-%d")

print("Days per split (expected S1 33/7/7, S2-S3 20/4/5, S4-S6 31/7/6):")
print(splits.pivot_table(index="space_id", columns="split", values="date", aggfunc="size")[["train", "val", "test"]])
print("\nTest period per space:")
print(splits[splits["split"] == "test"].groupby("space_id")["date"].agg(["min", "max"]).to_string())
