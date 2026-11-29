# src/recommender/make_campus_calendar.py   (Step 35)
# ROBOD (real 2021 dates) and SDU (synthetic dates) do not share a calendar. This places SDU's
# validation and test days on the library's (S1) dates, so all six rooms can be compared at the same moments.
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage import PROCESSED, TS_FORMAT, connect  # noqa: E402

s = pd.read_csv(PROCESSED / "time_splits.csv", parse_dates=["date"])
rows = []
for sp, g in s.groupby("space_id"):
    for _, r in g.iterrows():                      # ROBOD rooms keep their real dates
        rows.append({"space_id": sp, "source_date": r["date"], "campus_date": r["date"], "split": r["split"]})
cal = pd.DataFrame(rows)

ref = s[s["space_id"] == "S1"]
for sp in ["S4", "S5", "S6"]:
    cal = cal[cal["space_id"] != sp]
    for split in ["train", "val", "test"]:
        src = s[(s["space_id"] == sp) & (s["split"] == split)]["date"].sort_values().tolist()
        dst = ref[ref["split"] == split]["date"].sort_values().tolist()
        dst = dst[-len(src):] if len(src) <= len(dst) else dst      # align to the latest S1 dates
        src = src[-len(dst):]
        cal = pd.concat([cal, pd.DataFrame({"space_id": sp, "source_date": src,
                                            "campus_date": dst, "split": split})])

cal = cal.sort_values(["space_id", "source_date"]).reset_index(drop=True)
cal.to_csv(PROCESSED / "campus_calendar.csv", index=False)
db = cal.copy()
for c in ["source_date", "campus_date"]:
    db[c] = pd.to_datetime(db[c]).dt.strftime(TS_FORMAT)
with connect() as con:                             # the dashboard reads it from the database
    con.execute("DELETE FROM campus_calendar")
    db.to_sql("campus_calendar", con, if_exists="append", index=False)

summary = cal[cal["split"].isin(["val", "test"])].groupby("campus_date")["space_id"].apply(
    lambda x: " ".join(sorted(x)))
print("Rooms with data on each validation/test campus day:")
print(summary.to_string())
