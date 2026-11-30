# src/detection/evaluate.py   (Steps 17 and 19)
# Scores every model on the TEST frames with the threshold chosen on validation (Step 14),
# at 640 and 1280 pixels, and tests whether the best model is significantly better (Wilcoxon).
# Writes results/benchmark_test_{640,1280}.csv (one row per model and frame), which later steps use.
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from counts import count_at, load_raw

best = pd.read_csv("results/best_thresholds.csv")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)


def short(m):
    return "yolo26s_finetuned" if "yolo26s_cepdof" in m else ("yolo11s_finetuned" if "yolo11s_cepdof" in m
           else ("yolov8s_finetuned" if "yolov8s_cepdof" in m else m.replace(".pt", "")))


def score(raw, thresholds):
    """Predicted counts at each model's threshold, plus the summary table."""
    parts = []
    for m, g in raw.groupby("model"):
        if m not in thresholds:
            continue
        g = g.copy()
        g["threshold"] = thresholds[m]
        g["pred"] = count_at(g, thresholds[m])
        parts.append(g.drop(columns=["confs", "conf_list"]))
    d = pd.concat(parts, ignore_index=True)
    d["err"] = d["pred"] - d["gt"]
    d["abs_err"] = d["err"].abs()
    per_ds = d.groupby(["model", "dataset"]).agg(MAE=("abs_err", "mean"), within_2=("abs_err", lambda e: (e <= 2).mean()),
                                                bias=("err", "mean"), frames=("err", "size"))
    summary = per_ds.groupby("model").agg(macro_MAE=("MAE", "mean"), within_2=("within_2", "mean"),
                                          macro_bias=("bias", "mean"))
    pooled = d.groupby("model").agg(pooled_MAE=("abs_err", "mean"), RMSE=("err", lambda e: np.sqrt((e ** 2).mean())),
                                    ms_per_frame=("ms", "mean"), threshold=("threshold", "first"))
    return d, per_ds, summary.join(pooled).sort_values("macro_MAE")


for imgsz in [640, 1280]:
    path = f"results/raw_test_{imgsz}.csv"
    if not os.path.exists(path):
        print(f"skip {imgsz} px: run  python src/detection/benchmark.py test {imgsz}  first")
        continue
    raw = load_raw(path)
    thr = best[best["imgsz"] == imgsz].set_index("model")["threshold"].to_dict()
    d, per_ds, summary = score(raw, thr)
    d[["model", "dataset", "sequence", "image_path", "gt", "pred", "ms"]].to_csv(
        f"results/benchmark_test_{imgsz}.csv", index=False)
    per_ds.round(3).to_csv(f"results/detection_by_dataset_{imgsz}.csv")
    summary.round(3).to_csv(f"results/detection_summary_{imgsz}.csv")
    print(f"\n===== Test results at {imgsz} px (thresholds from validation) =====")
    print(summary.rename(index=short).round(2).to_string())
    print("\nMAE per test dataset:")
    print(per_ds["MAE"].unstack().rename(index=short).round(2).to_string())

    # Wilcoxon signed-rank test: the best model against every other model, on the same frames
    top = summary.index[0]
    e = d.pivot_table(index=["dataset", "sequence", "image_path"], columns="model", values="abs_err")
    rows = []
    for m in summary.index[1:]:
        both = e[[top, m]].dropna()
        stat, p = wilcoxon(both[top], both[m])
        rows.append({"best": short(top), "vs": short(m), "frames": len(both), "mean_abs_err_best": both[top].mean(),
                     "mean_abs_err_other": both[m].mean(), "p_value": p})
    w = pd.DataFrame(rows)
    w.to_csv(f"results/detection_wilcoxon_{imgsz}.csv", index=False)
    print(f"\nWilcoxon signed-rank tests ({short(top)} vs each model, per-frame absolute errors):")
    print(w.round(4).to_string(index=False))

    # Sensitivity check from the paper: 1280-px test frames scored with the 640-px thresholds
    if imgsz == 1280:
        thr640 = best[best["imgsz"] == 640].set_index("model")["threshold"].to_dict()
        if thr640:
            _, _, s640 = score(raw, thr640)
            print("\nSensitivity (not for model selection): 1280 px with the 640-px thresholds, macro MAE:")
            print(s640["macro_MAE"].rename(index=short).round(2).to_string())
