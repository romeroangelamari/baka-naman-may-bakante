# src/forecasting/lgbm_core.py
# LightGBM features and training, as functions, so lgbm_model.py (Step 30), end_to_end.py (Step 40)
# and the tests all use exactly the same code.
import lightgbm as lgb
import numpy as np
import pandas as pd

from common import HORIZONS, SDU

PARAMS = dict(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=20,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=42)


def build_features(g, cap, h, sp, col):
    """One row per target interval t. Every input comes from time t-h or earlier,
    so the model only uses what would be known when the forecast is made."""
    g = g.set_index("ts").sort_index()
    y = g[col] / cap                                    # occupancy as a share of capacity
    lag = lambda k: y.shift(h + k, freq="15min").reindex(g.index)   # noqa: E731
    f = pd.DataFrame(index=g.index)
    f["now"] = lag(0)                                   # latest count when forecasting
    f["lag_15"], f["lag_30"], f["lag_45"] = lag(1), lag(2), lag(3)
    f["mean_last_hour"] = pd.concat([lag(k) for k in range(4)], axis=1).mean(axis=1)
    f["change_last_hour"] = lag(0) - lag(3)
    f["same_time_yesterday"] = y.shift(96, freq="15min").reindex(g.index)
    slot = g.index.hour * 4 + g.index.minute // 15
    f["slot"] = slot                                    # time of day of the target
    f["weekday"] = -1 if sp in SDU else g.index.dayofweek
    train = (g["split"] == "train").values
    profile = y[train].groupby(slot[train]).mean()      # typical training day at this time
    f["typical"] = profile.reindex(slot).values
    f["capacity"] = cap
    f["space"] = sp
    f["target"] = (g["count_true"] / cap).values        # always learn the real occupancy
    f["split"] = g["split"].values
    return f


def fit_predict(occ, cap, col, horizons=HORIZONS, verbose=True):
    """Train one point model (L1) and one cautious model (90% quantile) per horizon on all spaces together.
    Returns forecasts in people for the validation and test intervals."""
    preds = []
    for hname, h in horizons.items():
        data = pd.concat([build_features(g, cap[sp], h, sp, col) for sp, g in occ.groupby("space_id")])
        data["space"] = data["space"].astype("category")
        X_cols = [c for c in data.columns if c not in ["target", "split"]]
        tr = data[(data["split"] == "train") & data["target"].notna()]
        va = data[(data["split"] == "val") & data["target"].notna()]
        point = lgb.LGBMRegressor(objective="l1", **PARAMS)                      # yhat
        point.fit(tr[X_cols], tr["target"], eval_set=[(va[X_cols], va["target"])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        upper = lgb.LGBMRegressor(objective="quantile", alpha=0.9, **PARAMS)     # yhat_upper (cautious)
        upper.fit(tr[X_cols], tr["target"], eval_set=[(va[X_cols], va["target"])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        if verbose:
            print(f"{hname}: trained on {len(tr)} rows, best rounds {point.best_iteration_} / {upper.best_iteration_}")
        out = data[data["split"].isin(["val", "test"])].copy()
        c = out["capacity"].values
        out["yhat"] = np.clip(point.predict(out[X_cols]) * c, 0, c)
        out["yhat_upper"] = np.maximum(np.clip(upper.predict(out[X_cols]) * c, 0, c), out["yhat"])
        out["actual"] = out["target"] * c
        out["horizon"] = hname
        out = out.reset_index().rename(columns={"space": "space_id"})
        out["space_id"] = out["space_id"].astype(str)
        preds.append(out[["space_id", "ts", "horizon", "split", "actual", "yhat", "yhat_upper"]])
    return pd.concat(preds, ignore_index=True)
