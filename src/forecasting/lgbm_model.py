# src/forecasting/lgbm_model.py   (Step 30)
# Trains LightGBM at 15, 30 and 60 minutes and compares it with persistence and Prophet.
# Run twice:  python src/forecasting/lgbm_model.py true   and   python src/forecasting/lgbm_model.py detector
import sys

import pandas as pd

from common import HORIZONS, load_series, metrics
from lgbm_core import fit_predict

SOURCE = sys.argv[1] if len(sys.argv) > 1 else "true"      # "true" or "detector"
col = "count_true" if SOURCE == "true" else "count_detector"
DAY_START, DAY_END = 8, 20

occ, cap = load_series()
occ = occ.dropna(subset=["split"])
preds = fit_predict(occ, cap, col)
preds.to_csv(f"results/lgbm_preds_{SOURCE}.csv", index=False)

rows = []
for (sp, hname, split), s in preds.groupby(["space_id", "horizon", "split"]):
    for period in ["all_hours", "8am_8pm"]:
        q = s if period == "all_hours" else s[s["ts"].dt.hour.between(DAY_START, DAY_END - 1)]
        q = q[q["actual"].notna()]
        rows.append({"space_id": sp, "source": SOURCE, "model": "lightgbm", "horizon": hname,
                     "split": split, "period": period, **metrics(q["actual"], q["yhat"]),
                     "below_upper": (q["actual"] <= q["yhat_upper"]).mean()})
res = pd.DataFrame(rows).round(3)
res.to_csv(f"results/lgbm_metrics_{SOURCE}.csv", index=False)

# Comparison table: test period, 8 AM to 8 PM
b = pd.read_csv(f"results/baseline_preds_{SOURCE}.csv", parse_dates=["ts"])
b = b[(b["split"] == "test") & b["ts"].dt.hour.between(DAY_START, DAY_END - 1) & b["actual"].notna()]
b["abs_err"] = (b["actual"] - b["pred"]).abs()
pers = b[b["model"] == "persistence"].groupby(["space_id", "horizon"])["abs_err"].mean().unstack()
prop = pd.read_csv(f"results/prophet_metrics_{SOURCE}.csv")
prop = prop[(prop["split"] == "test") & (prop["period"] == "8am_8pm")].set_index("space_id")["MAE"]
lg = res[(res["split"] == "test") & (res["period"] == "8am_8pm")]
table = pd.DataFrame({"prophet": prop})
for hname in HORIZONS:
    table[f"persistence {hname}"] = pers[hname]
    table[f"lightgbm {hname}"] = lg[lg["horizon"] == hname].set_index("space_id")["MAE"]
table["training_profile"] = b[(b["model"] == "train_profile") & (b["horizon"] == "15min")].groupby("space_id")["abs_err"].mean()
table["share_below_upper (target 0.90)"] = lg.groupby("space_id")["below_upper"].mean()
table.round(3).to_csv(f"results/forecast_comparison_{SOURCE}.csv")      # paper Tables XIII and XIV

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(f"\nTest MAE, 8 AM to 8 PM (people), inputs = {col}, scored against count_true:")
print(table.round(2))
print("\n(S2's test week is empty, so its scores are not meaningful.)")
