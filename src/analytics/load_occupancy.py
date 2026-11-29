# src/analytics/load_occupancy.py   (Steps 22-23)
# Loads the room-level counts of ROBOD (S1-S3) and SDU (S4-S6), cleans them, turns them into
# 15-minute medians, and saves them as count_true in the occupancy table. Prints what each cleaning rule changed.
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage import RAW, TS_FORMAT, connect  # noqa: E402

ROBOD = {"S1": "Room4", "S2": "Room1", "S3": "Room2"}       # virtual space -> ROBOD room
SDU = {"S4": "room_1", "S5": "room_2", "S6": "room_3"}     # virtual space -> SDU room
SDU_START = "2018-03-05"                                   # first Monday of SDU's first month


def find(pattern):
    hits = [p for p in glob.glob(str(RAW / "**" / pattern), recursive=True)]
    if len(hits) != 1:
        raise SystemExit(f"Expected one file named {pattern} under data/raw, found {len(hits)}: {hits}")
    return hits[0]


def read_robod(room):
    d = pd.read_csv(find(f"combined_{room}.csv"), usecols=["timestamp", "occupant_count [number]"])
    ts = pd.to_datetime(d["timestamp"].str[:16])           # "2021-09-07 00:05 +08:00" -> local time
    return pd.Series(d["occupant_count [number]"].values, index=ts, name="count")


def read_sdu(room):
    """SDU hides real dates: its DayId numbers are shuffled. Order the days by Year and Month and put them
    on consecutive weekdays (synthetic dates). The order of days within a month remains unknown."""
    d = pd.read_csv(find(f"occupant_count_{room}.csv"))
    day_ids = (d.groupby("DayId")[["Year", "Month"]].first()
                .sort_values(["Year", "Month"], kind="stable").index.tolist())
    dates = pd.bdate_range(SDU_START, periods=len(day_ids))
    day_of = dict(zip(day_ids, dates))
    ts = d["DayId"].map(day_of) + pd.to_timedelta(d["Time"])
    return pd.Series(d[room].values, index=ts, name="count")


def clean_and_resample(s, capacity):
    """Rules (counts reported in the paper): duplicates keep the first reading, negative counts -> 0,
    15-minute median (ignores one-off spikes), missing intervals stay missing (never 0), cap at capacity."""
    report = {"raw_readings": len(s), "duplicates": int(s.index.duplicated().sum())}
    s = s[~s.index.duplicated(keep="first")].sort_index()
    report["negatives"] = int((s < 0).sum())
    s = s.clip(lower=0)
    days = pd.DatetimeIndex(sorted(set(s.index.normalize())))
    grid = pd.DatetimeIndex(np.concatenate([pd.date_range(d, periods=96, freq="15min") for d in days]))
    q = s.resample("15min").median().reindex(grid)              # only days that have data
    report["missing_intervals"] = int(q.isna().sum())
    report["above_capacity"] = int((q > capacity).sum())
    q = q.clip(upper=capacity)
    report["days"] = len(days)
    report["intervals"] = int(q.notna().sum())
    return q, report


if __name__ == "__main__":
    with connect() as con:
        cap = pd.read_sql("SELECT space_id, capacity FROM spaces", con).set_index("space_id")["capacity"]
    parts, reports = [], {}
    for sp, room in {**ROBOD, **SDU}.items():
        raw = read_robod(room) if sp in ROBOD else read_sdu(room)
        q, reports[sp] = clean_and_resample(raw, cap[sp])
        reports[sp]["max_raw"] = raw.max()
        parts.append(pd.DataFrame({"space_id": sp, "ts": q.index.strftime(TS_FORMAT), "count_true": q.values}))
    occ = pd.concat(parts, ignore_index=True)
    occ["count_detector"] = np.nan                               # filled by inject_errors.py (Step 25)
    with connect() as con:
        con.execute("DELETE FROM occupancy")
        occ.to_sql("occupancy", con, if_exists="append", index=False, chunksize=5000)
    pd.set_option("display.width", 200)
    print("Cleaning report (report these counts in the paper):")
    print(pd.DataFrame(reports).T.round().astype(int).to_string())
    print(f"\nSaved {len(occ)} rows to the occupancy table")
