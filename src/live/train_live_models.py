# src/live/train_live_models.py
# Trains the same LightGBM models as Step 30 on detector-like counts and SAVES them, so the live
# forecast job can use them every 15 minutes. Run once from the project folder:
#   python src/live/train_live_models.py
import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, "src/forecasting")
sys.path.insert(0, "src/live")
from common import HORIZONS, load_series  # noqa: E402
from features import features, typical_profile  # noqa: E402

OUT = Path("models/live")
OUT.mkdir(parents=True, exist_ok=True)
PARAMS = dict(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=20,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=42)

occ, cap = load_series()
occ = occ.dropna(subset=["split"])
parts = {h: [] for h in HORIZONS}
for sp, g in occ.groupby("space_id"):
    g = g.set_index("ts").sort_index()
    share = g["count_detector"] / cap[sp]
    typical = typical_profile(share[g["split"] == "train"])      # typical day from training days only
    for hname, h in HORIZONS.items():
        f = features(share, cap[sp], h, sp, g.index, typical)
        f["target"] = (g["count_true"] / cap[sp]).values       # always learn the real occupancy
        f["split"] = g["split"].values
        parts[hname].append(f)

for hname, h in HORIZONS.items():
    data = pd.concat(parts[hname])
    data["space"] = data["space"].astype(str).astype("category")
    X_cols = [c for c in data.columns if c not in ["target", "split"]]
    tr = data[(data["split"] == "train") & data["target"].notna()]
    va = data[(data["split"] == "val") & data["target"].notna()]
    for kind, model in [("point", lgb.LGBMRegressor(objective="l1", **PARAMS)),
                        ("upper", lgb.LGBMRegressor(objective="quantile", alpha=0.9, **PARAMS))]:
        model.fit(tr[X_cols], tr["target"], eval_set=[(va[X_cols], va["target"])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        model.booster_.save_model(str(OUT / f"lgbm_{hname}_{kind}.txt"), num_iteration=model.best_iteration_)
        te = data[(data["split"] == "test") & data["target"].notna()]
        te = te[(te.index.hour >= 8) & (te.index.hour < 20)]
        err = pd.Series(np.abs(model.predict(te[X_cols]) - te["target"].values) * te["capacity"].values,
                        index=te["space"].astype(str).values)
        by_space = ", ".join(f"{s} {v:.2f}" for s, v in err.groupby(level=0).mean().items())
        print(f"{hname} {kind}: best round {model.best_iteration_}; test MAE 8 AM-8 PM by space: {by_space}")
    json.dump({"X_cols": X_cols, "spaces": list(data["space"].cat.categories)},
              open(OUT / f"lgbm_{hname}_columns.json", "w"))
print(f"Saved the models in {OUT}/. The point-model MAE should be close to Table XIV (LightGBM columns).")
