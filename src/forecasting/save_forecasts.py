# src/forecasting/save_forecasts.py   (Step 33)
# Puts the LightGBM and Prophet forecasts (validation and test days) into the forecasts table.
# Model names carry the input and horizon: lgbm_det_15min ... lgbm_true_60min, prophet_det, prophet_true.
import pandas as pd

from common import get_engine

SHORT = {"true": "true", "detector": "det"}
parts = []
for source, tag in SHORT.items():
    lg = pd.read_csv(f"results/lgbm_preds_{source}.csv", parse_dates=["ts"])
    lg["model"] = "lgbm_" + tag + "_" + lg["horizon"]
    lg["yhat_lower"] = None
    parts.append(lg[["space_id", "ts", "model", "yhat", "yhat_lower", "yhat_upper"]])
    pr = pd.read_csv(f"results/prophet_preds_{source}.csv", parse_dates=["ts"])
    pr["model"] = "prophet_" + tag                     # the same forecast at every horizon
    parts.append(pr[["space_id", "ts", "model", "yhat", "yhat_lower", "yhat_upper"]])

fc = pd.concat(parts, ignore_index=True).drop_duplicates(["space_id", "ts", "model"])
fc[["yhat", "yhat_lower", "yhat_upper"]] = fc[["yhat", "yhat_lower", "yhat_upper"]].astype(float).round(3)
fc["ts"] = fc["ts"].dt.strftime("%Y-%m-%d %H:%M:%S")

with get_engine() as con:
    con.execute("DELETE FROM forecasts")
    fc.to_sql("forecasts", con, if_exists="append", index=False, chunksize=5000)

print(fc.groupby("model").agg(rows=("ts", "size"), spaces=("space_id", "nunique"),
                              first=("ts", "min"), last=("ts", "max")).to_string())
print(f"\nSaved {len(fc)} forecast rows to the forecasts table")
