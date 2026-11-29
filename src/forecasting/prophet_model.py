# src/forecasting/prophet_model.py   (Step 29)
# One Prophet model per space; compares it with the baselines on the test days, 8 AM to 8 PM.
#   python src/forecasting/prophet_model.py true        (and: ... detector)
import sys

import pandas as pd

from common import load_series, metrics
from prophet_core import fit_predict

SOURCE = sys.argv[1] if len(sys.argv) > 1 else "true"      # "true" or "detector"
col = "count_true" if SOURCE == "true" else "count_detector"
DAY_START, DAY_END = 8, 20                                   # "daytime" = 8 AM to 8 PM

occ, cap = load_series()
out_all = fit_predict(occ, cap, col)
rows = []
for sp, out in out_all.groupby("space_id"):
    for split in ["val", "test"]:
        for period in ["all_hours", "8am_8pm"]:
            s = out[out["split"] == split]
            if period == "8am_8pm":
                s = s[s["ts"].dt.hour.between(DAY_START, DAY_END - 1)]
            s = s[s["count_true"].notna()]
            inside = ((s["count_true"] >= s["yhat_lower"]) & (s["count_true"] <= s["yhat_upper"])).mean()
            rows.append({"space_id": sp, "source": SOURCE, "model": "prophet", "split": split,
                         "period": period, **metrics(s["count_true"], s["yhat"]),
                         "coverage_80": inside})
preds = [out_all]

res = pd.DataFrame(rows).round(3)
res.to_csv(f"results/prophet_metrics_{SOURCE}.csv", index=False)
pd.concat(preds).to_csv(f"results/prophet_preds_{SOURCE}.csv", index=False)

# Compare with the baselines on the same test intervals, daytime only
b = pd.read_csv(f"results/baseline_preds_{SOURCE}.csv", parse_dates=["ts"])
b = b[(b["split"] == "test") & b["ts"].dt.hour.between(DAY_START, DAY_END - 1) & b["actual"].notna()]
b["name"] = b["model"] + " " + b["horizon"]
b["abs_err"] = (b["actual"] - b["pred"]).abs()
base = b.groupby(["space_id", "name"])["abs_err"].mean().unstack()
keep = ["persistence 15min", "persistence 60min", "previous_day 15min", "train_profile 15min"]
table = base[[c for c in keep if c in base.columns]].rename(columns=lambda c: c.replace(" 15min", ""))
p = res[(res["split"] == "test") & (res["period"] == "8am_8pm")].set_index("space_id")
table["prophet"] = p["MAE"]
table["prophet_coverage_80"] = p["coverage_80"]

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
print(f"\nTest MAE, 8 AM to 8 PM (people), inputs = {col}, scored against count_true:")
print(table.round(2))
print("\n(S2's test week is empty, so its scores are not meaningful.)")