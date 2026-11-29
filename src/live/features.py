# src/live/features.py
# The same LightGBM features as Step 30 (lgbm_model.py), built for any list of target times.
# Shared by train_live_models.py and forecast_job.py, so training and live use identical inputs.
import numpy as np
import pandas as pd

SDU = ["S4", "S5", "S6"]          # synthetic dates: no real weekday
STEP = pd.Timedelta(minutes=15)


def typical_profile(share):
    """Average share of capacity at each 15-minute slot of the day (the 'typical day')."""
    slot = share.index.hour * 4 + share.index.minute // 15
    return share.groupby(slot).mean()


def features(share, cap, h, space, targets, typical):
    """share: detector-like count / capacity, indexed by 15-minute timestamps.
    One row per target time t; every input comes from t - h intervals or earlier."""
    get = share.get
    rows = []
    for t in targets:
        lags = [get(t - (h + k) * STEP, np.nan) for k in range(4)]
        known = [v for v in lags if not pd.isna(v)]
        slot = t.hour * 4 + t.minute // 15
        rows.append({
            "now": lags[0], "lag_15": lags[1], "lag_30": lags[2], "lag_45": lags[3],
            "mean_last_hour": float(np.mean(known)) if known else np.nan,
            "change_last_hour": lags[0] - lags[3],
            "same_time_yesterday": get(t - pd.Timedelta(days=1), np.nan),
            "slot": slot,
            "weekday": -1 if space in SDU else t.dayofweek,
            "typical": typical.get(slot, np.nan),
            "capacity": cap,
            "space": space,
        })
    f = pd.DataFrame(rows, index=pd.DatetimeIndex(targets, name="ts"))
    f["space"] = f["space"].astype("category")
    return f
