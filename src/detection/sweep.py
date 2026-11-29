# src/detection/sweep.py   (Step 14)
# Chooses each model's confidence threshold on the VALIDATION frames (CEPDOF lunch3), separately for
# 640 and 1280 pixels, by trying 0.10, 0.15, ..., 0.60 and keeping the one with the lowest count MAE.
import os

import numpy as np
import pandas as pd

from counts import THRESHOLDS, count_at, load_raw

best = []
for imgsz in [640, 1280]:
    path = f"results/raw_val_{imgsz}.csv"
    if not os.path.exists(path):
        print(f"skip {imgsz} px: run  python src/detection/benchmark.py val {imgsz}  first")
        continue
    raw = load_raw(path)
    grid = {}
    for m, g in raw.groupby("model"):
        grid[m] = {t: np.abs(count_at(g, t) - g["gt"].values).mean() for t in THRESHOLDS}
    grid = pd.DataFrame(grid).T
    grid.columns = [f"{t:.2f}" for t in THRESHOLDS]
    grid.to_csv(f"results/threshold_grid_{imgsz}.csv")
    print(f"\nValidation MAE by threshold, {imgsz} px:")
    print(grid.round(2).to_string())
    for m, row in grid.iterrows():
        best.append({"model": m, "imgsz": imgsz, "threshold": float(row.idxmin()), "val_mae": round(row.min(), 3)})

best = pd.DataFrame(best)
best.to_csv("results/best_thresholds.csv", index=False)
print("\nBest threshold per model (saved to results/best_thresholds.csv):")
print(best.sort_values(["imgsz", "val_mae"]).to_string(index=False))
edge = best[best["threshold"].isin([THRESHOLDS.min(), THRESHOLDS.max()])]
if len(edge):
    print("\nNote: these models are best at the edge of the range, so their true best may lie outside it:")
    print(edge.to_string(index=False))
