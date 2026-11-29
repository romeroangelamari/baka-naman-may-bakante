# src/analytics/inject_errors.py   (Step 25)
# Turns the perfect ROBOD/SDU counts into "detector-like" counts using the errors YOLO26n actually made
# on the test frames at 1280 px (Step 17), and saves them in count_detector.
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage import RESULTS, SEED, connect  # noqa: E402
from injection import add_levels, inject, make_pools, pool_summary  # noqa: E402

MODEL = "yolo26n.pt"                       # the selected detector
IMGSZ = 1280
EXCLUDE = ["scut_head", "library_seats"]   # not overhead room views like the study spaces
MAX_GT = 90                                # largest room in the study (S4 = 84 seats), rounded up


def detector_errors(model=MODEL, imgsz=IMGSZ):
    bench = pd.read_csv(RESULTS / f"benchmark_test_{imgsz}.csv")
    names = bench["model"].str.replace("\\", "/", regex=False)        # Windows paths use backslashes
    err = bench[names == model]
    if err.empty:
        raise SystemExit(f"{model} not found in benchmark_test_{imgsz}.csv. Models there: {sorted(bench['model'].unique())}")
    err = err[(err["gt"] <= MAX_GT) & (~err["dataset"].isin(EXCLUDE))]
    return add_levels(err)


if __name__ == "__main__":
    err = detector_errors()
    err[["dataset", "image_path", "gt", "pred", "e", "ratio", "level"]].to_csv(RESULTS / "detector_errors.csv", index=False)
    pools = make_pools(err)
    summ = pool_summary(err)
    summ.round(3).to_csv(RESULTS / "error_pools.csv")
    print(f"YOLO26n test errors at {IMGSZ} px by crowd level (paper Table XI):")
    print(summ.round(2).to_string())

    rng = np.random.default_rng(SEED)
    with connect() as con:
        cap = pd.read_sql("SELECT space_id, capacity FROM spaces", con).set_index("space_id")["capacity"]
        occ = pd.read_sql("SELECT space_id, ts, count_true FROM occupancy ORDER BY space_id, ts", con)
        parts = []
        for sp, g in occ.groupby("space_id", sort=True):
            g = g.copy()
            g["count_detector"] = inject(g["count_true"].values, cap[sp], pools, rng)
            parts.append(g)
        occ = pd.concat(parts)
        con.executemany("UPDATE occupancy SET count_detector = ? WHERE space_id = ? AND ts = ?",
                        [(None if pd.isna(v) else float(v), s, t)
                         for v, s, t in occ[["count_detector", "space_id", "ts"]].itertuples(index=False)])

    d = occ.dropna(subset=["count_true"])
    d = d.assign(err=d["count_detector"] - d["count_true"])
    check = d.groupby("space_id").agg(intervals=("err", "size"), MAE=("err", lambda e: e.abs().mean()),
                                      bias=("err", "mean"))
    print("\nInjected error per space (detector-like minus true count, people):")
    print(check.round(2).to_string())
    print(f"\nSaved count_detector for {d['count_detector'].notna().sum()} intervals")
