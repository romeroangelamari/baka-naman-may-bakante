# src/analytics/indicators.py   (Step 24)
# Utilization indicators per space over daytime intervals (8 AM to 8 PM), as a share of capacity,
# plus the hourly and weekday profiles. Weekday profiles only for ROBOD (SDU weekdays are synthetic).
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage import RESULTS, connect  # noqa: E402

DAY_START, DAY_END = 8, 20

with connect() as con:
    occ = pd.read_sql("SELECT space_id, ts, count_true FROM occupancy", con, parse_dates=["ts"])
    spaces = pd.read_sql("SELECT space_id, name, capacity FROM spaces", con).set_index("space_id")
occ = occ.dropna(subset=["count_true"])
occ["share"] = occ["count_true"] / occ["space_id"].map(spaces["capacity"])
day = occ[(occ["ts"].dt.hour >= DAY_START) & (occ["ts"].dt.hour < DAY_END)].copy()

rows = []
for sp, g in day.groupby("space_id"):
    cap = spaces.loc[sp, "capacity"]
    whole = occ[occ["space_id"] == sp]                     # daily peak over the whole day, as in the paper
    daily_peak = whole.groupby(whole["ts"].dt.date)["count_true"].max()
    rows.append({"space": f"{sp} {spaces.loc[sp, 'name']}", "capacity": cap,
                 "mean_occupancy_%": 100 * g["share"].mean(),
                 "peak_people": g["count_true"].max(), "peak_%": 100 * g["count_true"].max() / cap,
                 "median_daily_peak": daily_peak.median(),
                 "intervals_80%_full_%": 100 * (g["share"] >= 0.8).mean(),
                 "intervals_empty_%": 100 * (g["count_true"] == 0).mean()})
table = pd.DataFrame(rows)
table.round(2).to_csv(RESULTS / "indicators.csv", index=False)

day["hour"] = day["ts"].dt.hour
hourly = day.pivot_table(index="hour", columns="space_id", values="share", aggfunc="mean")
hourly.round(4).to_csv(RESULTS / "hourly_profile.csv")
robod = day[day["space_id"].isin(["S1", "S2", "S3"])].copy()
robod["weekday"] = robod["ts"].dt.day_name().str[:3]
weekday = robod.pivot_table(index="weekday", columns="space_id", values="share", aggfunc="mean")
weekday = weekday.reindex([d for d in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] if d in weekday.index])
weekday.round(4).to_csv(RESULTS / "weekday_profile.csv")

pd.set_option("display.width", 200)
print("Utilization indicators, 8 AM to 8 PM (paper Table X):")
print(table.round(2).to_string(index=False))
print("\nAverage share of capacity by hour:")
print((100 * hourly).round(1).to_string())
