# src/forecasting/prophet_core.py
# Prophet training as a function, so prophet_model.py (Step 29) and end_to_end.py (Step 40) share it.
import logging

import pandas as pd
from prophet import Prophet

from common import SDU

logging.getLogger("cmdstanpy").disabled = True
logging.getLogger("prophet").setLevel(logging.WARNING)


def fit_predict(occ, cap, col, verbose=True):
    """One Prophet model per space, trained on the training days of `col`.
    Returns forecasts for the validation and test intervals (people, clipped to 0..capacity)."""
    preds = []
    for sp, g in occ.groupby("space_id"):
        g = g.sort_values("ts")
        train = g[(g["split"] == "train") & g[col].notna()]
        m = Prophet(growth="flat", daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=False,
                    interval_width=0.8)
        m.add_seasonality(name="daily", period=1, fourier_order=10)      # sharp daily pattern
        if sp not in SDU:                                                  # SDU weekdays are synthetic
            m.add_seasonality(name="weekly", period=7, fourier_order=3)
        m.fit(train[["ts", col]].rename(columns={"ts": "ds", col: "y"}))
        future = g[g["split"].isin(["val", "test"])][["ts", "split", "count_true"]].reset_index(drop=True)
        fc = m.predict(future[["ts"]].rename(columns={"ts": "ds"}))
        out = future.copy()
        for c in ["yhat", "yhat_lower", "yhat_upper"]:
            out[c] = fc[c].clip(0, cap[sp]).values
        out["space_id"] = sp
        preds.append(out)
        if verbose:
            print(f"  Prophet {sp}: fitted on {len(train)} intervals")
    return pd.concat(preds, ignore_index=True)
