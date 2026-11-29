# src/live/forecast_job.py
# Every 15 minutes: (1) turns the per-minute camera counts into 15-minute medians in the occupancy
# table, (2) forecasts each room with the saved LightGBM models (15, 30, 60 minutes ahead), and
# (3) once a day refits Prophet per room for forecasts further ahead. The dashboard reads the results.
# Run on the always-on computer:   python src/live/forecast_job.py        (Ctrl+C stops it)
import json
import logging
import os
import sqlite3
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, "src/live")
from features import features, typical_profile  # noqa: E402

DB_PATH = Path(os.getenv("BAKANTE_DB", "app/live.db"))
MODELS = Path("models/live")
HORIZONS = {"15min": 1, "30min": 2, "60min": 4}
TZ = "Asia/Manila"
STEP = pd.Timedelta(minutes=15)
logging.getLogger("cmdstanpy").disabled = True


def now_local():
    return pd.Timestamp.now(tz=TZ).tz_localize(None)


def fmt(ts):
    return [f"{t:%Y-%m-%d %H:%M:%S}" for t in ts]


def update_occupancy(con, since):
    """15-minute median of the per-minute counts, like the study's resampling (Step 22)."""
    raw = pd.read_sql("SELECT space_id, ts, people FROM live_counts WHERE ts >= ?", con,
                      params=(f"{since:%Y-%m-%d %H:%M:%S}",), parse_dates=["ts"])
    if raw.empty:
        return 0
    raw["slot"] = raw["ts"].dt.floor("15min")
    med = raw.groupby(["space_id", "slot"])["people"].median().reset_index()
    con.executemany("INSERT INTO occupancy (space_id, ts, count_true, count_detector) VALUES (?, ?, NULL, ?) "
                    "ON CONFLICT(space_id, ts) DO UPDATE SET count_detector = excluded.count_detector",
                    list(zip(med["space_id"], fmt(med["slot"]), med["people"].astype(float))))
    return len(med)


def load_models():
    out = {}
    for hname in HORIZONS:
        meta = json.load(open(MODELS / f"lgbm_{hname}_columns.json"))
        out[hname] = (lgb.Booster(model_file=str(MODELS / f"lgbm_{hname}_point.txt")),
                      lgb.Booster(model_file=str(MODELS / f"lgbm_{hname}_upper.txt")), meta)
    return out


def lightgbm_forecasts(con, models, now):
    """For each horizon h, forecast every slot up to h intervals after the current slot.
    The dashboard then picks the model that matches each slot's lead time, as in the study."""
    spaces = pd.read_sql("SELECT space_id, capacity FROM spaces", con).set_index("space_id")["capacity"]
    occ = pd.read_sql("SELECT space_id, ts, count_detector FROM occupancy WHERE ts >= ?", con,
                      params=(f"{now - pd.Timedelta(days=60):%Y-%m-%d %H:%M:%S}",), parse_dates=["ts"])
    rows, current = [], now.floor("15min")
    for sp, cap in spaces.items():
        g = occ[occ["space_id"] == sp].set_index("ts").sort_index()
        share = (g["count_detector"] / cap).dropna()
        if share.empty:
            continue
        typical = typical_profile(share[share.index < current.normalize()])   # previous days only
        for hname, h in HORIZONS.items():
            point, upper, meta = models[hname]
            targets = [current + k * STEP for k in range(1, h + 1)]
            X = features(share, cap, h, sp, targets, typical)[meta["X_cols"]]
            X["space"] = pd.Categorical(X["space"].astype(str), categories=meta["spaces"])  # unseen room -> missing
            yhat = np.clip(point.predict(X) * cap, 0, cap)
            yup = np.maximum(np.clip(upper.predict(X) * cap, 0, cap), yhat)
            rows += [(sp, t, f"lgbm_det_{hname}", float(a), None, float(b)) for t, a, b in zip(fmt(targets), yhat, yup)]
    con.executemany("INSERT OR REPLACE INTO forecasts (space_id, ts, model, yhat, yhat_lower, yhat_upper) "
                    "VALUES (?, ?, ?, ?, ?, ?)", rows)
    return len(rows)


def prophet_forecasts(con, now):
    """Refit Prophet per room on its last 28 days (same settings as Step 29) and forecast to tomorrow night."""
    from prophet import Prophet
    spaces = pd.read_sql("SELECT space_id, capacity FROM spaces", con).set_index("space_id")["capacity"]
    occ = pd.read_sql("SELECT space_id, ts, count_detector FROM occupancy WHERE ts >= ?", con,
                      params=(f"{now - pd.Timedelta(days=28):%Y-%m-%d %H:%M:%S}",), parse_dates=["ts"])
    rows = []
    for sp, cap in spaces.items():
        g = occ[occ["space_id"] == sp].dropna(subset=["count_detector"])
        if g["ts"].dt.normalize().nunique() < 3:          # too little history yet
            continue
        weekly = g["ts"].dt.normalize().nunique() >= 14
        m = Prophet(growth="flat", daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=False,
                    interval_width=0.8)
        m.add_seasonality(name="daily", period=1, fourier_order=10)
        if weekly:
            m.add_seasonality(name="weekly", period=7, fourier_order=3)
        m.fit(g.rename(columns={"ts": "ds", "count_detector": "y"})[["ds", "y"]])
        future = pd.DataFrame({"ds": pd.date_range(now.floor("15min"), now.normalize() + pd.Timedelta(days=2),
                                                   freq="15min")})
        f = m.predict(future)
        lo, hi = f["yhat_lower"].clip(0, cap), f["yhat_upper"].clip(0, cap)
        rows += [(sp, t, "prophet_det", float(a), float(b), float(c))
                 for t, a, b, c in zip(fmt(f["ds"]), f["yhat"].clip(0, cap), lo, hi)]
    con.executemany("INSERT OR REPLACE INTO forecasts (space_id, ts, model, yhat, yhat_lower, yhat_upper) "
                    "VALUES (?, ?, ?, ?, ?, ?)", rows)
    return len(rows)


def main():
    models = load_models()
    last_prophet_day = None
    while True:
        now = now_local()
        with sqlite3.connect(DB_PATH, timeout=30) as con:
            n_occ = update_occupancy(con, now - pd.Timedelta(hours=3))
            n_lgb = lightgbm_forecasts(con, models, now)
            n_pr = 0
            if last_prophet_day != now.date():
                n_pr = prophet_forecasts(con, now)
                last_prophet_day = now.date()
            con.execute("DELETE FROM live_counts WHERE ts < ?", (f"{now - pd.Timedelta(days=2):%Y-%m-%d %H:%M:%S}",))
        print(f"{now:%H:%M} occupancy rows {n_occ}, LightGBM forecasts {n_lgb}, Prophet forecasts {n_pr}", flush=True)
        wait = ((now.floor("15min") + STEP + pd.Timedelta(seconds=30)) - now_local()).total_seconds()
        time.sleep(max(wait, 30))                        # run again 30 s after the next quarter hour


if __name__ == "__main__":
    main()
