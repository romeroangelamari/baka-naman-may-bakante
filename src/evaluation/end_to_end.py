# src/evaluation/end_to_end.py   (Step 40)
# How accurate must counting be? For each counting scenario, the whole chain is repeated:
#   inject that detector's errors -> retrain LightGBM and Prophet -> RSR on the same 500 requests
#   -> crowd simulation (soft reservations) -> compare with perfect counts.
#   python src/evaluation/end_to_end.py            (reuses finished scenarios; add --rerun to redo them all)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SRC = Path(__file__).resolve().parents[1]
for sub in ["", "analytics", "forecasting", "recommender"]:
    sys.path.insert(0, str(SRC / sub))
from storage import RESULTS, SEED  # noqa: E402
from injection import add_levels, inject, make_pools  # noqa: E402
from inject_errors import detector_errors  # noqa: E402
from common import load_series  # noqa: E402
import lgbm_core  # noqa: E402
import prophet_core  # noqa: E402
from data import load_calendar, load_campus, to_campus_time  # noqa: E402
from rsr import Scorer, make_requests, test_days  # noqa: E402
from simulate import simulate  # noqa: E402

# slug, label, error source, error multiplier k
SCENARIOS = [
    ("perfect", "Perfect counts", None, 0),
    ("calibrated", "Calibrated camera (CO2FISHEYE)", "co2fisheye", 1),
    ("yolo26n", "YOLO26n (selected)", "yolo26n.pt", 1),
    ("yolo26s", "YOLO26s", "yolo26s.pt", 1),
    ("yolov8s", "YOLOv8s", "yolov8s.pt", 1),
    ("yolo26s_ft", "YOLO26s fine-tuned", "models/yolo26s_cepdof/weights/best.pt", 1),
    ("yolo26n_x2", "YOLO26n errors x2", "yolo26n.pt", 2),
    ("yolo26n_x3", "YOLO26n errors x3", "yolo26n.pt", 3),
    ("yolo26n_x4", "YOLO26n errors x4", "yolo26n.pt", 4),
]
OVERFLOW_SIZES = [50, 100, 200]
OUT = RESULTS / "e2e_forecasts"
OUT.mkdir(exist_ok=True)


def pools_for(source):
    if source == "co2fisheye":
        path = RESULTS / "co2fisheye_errors.csv"
        if not path.exists():
            raise FileNotFoundError("run src/analytics/validate_injection.py first")
        return make_pools(add_levels(pd.read_csv(path), gt="gt", pred="cam"))
    err = detector_errors(source)
    return make_pools(err)


def scenario_series(occ, cap, source, k):
    """Counts the system would see in this scenario. Same seed and order as inject_errors.py,
    so the YOLO26n x1 scenario reproduces count_detector exactly."""
    occ = occ.copy()
    if source is None:
        occ["count_scn"] = occ["count_true"]
        return occ
    pools, rng = pools_for(source), np.random.default_rng(SEED)
    parts = []
    for sp, g in occ.sort_values(["space_id", "ts"]).groupby("space_id", sort=True):
        g = g.copy()
        g["count_scn"] = inject(g["count_true"].values, cap[sp], pools, rng, k=k)
        parts.append(g)
    return pd.concat(parts)


def forecasts_for(slug, source, k, occ, cap, rerun):
    path = OUT / f"{slug}.csv"
    if path.exists() and not rerun:
        return pd.read_csv(path, parse_dates=["ts"]), None
    s = scenario_series(occ, cap, source, k)
    lg = lgbm_core.fit_predict(s, cap, "count_scn", verbose=False)
    lg["model"] = "lgbm_det_" + lg["horizon"]
    pr = prophet_core.fit_predict(s, cap, "count_scn", verbose=False)
    pr["model"] = "prophet_det"
    fc = pd.concat([lg[["space_id", "ts", "model", "yhat", "yhat_upper"]],
                    pr[["space_id", "ts", "model", "yhat", "yhat_upper"]]], ignore_index=True)
    fc.to_csv(path, index=False)
    d = s.dropna(subset=["count_true", "count_scn"])
    pd.DataFrame({"count_MAE": [(d["count_scn"] - d["count_true"]).abs().mean()],
                  "count_bias": [(d["count_scn"] - d["count_true"]).mean()]}).to_csv(OUT / f"{slug}_counts.csv", index=False)
    return fc, s


def forecast_mae(fc, occ, model="lgbm_det_30min"):
    f = fc[fc["model"] == model].merge(occ[["space_id", "ts", "count_true", "split"]], on=["space_id", "ts"])
    f = f[(f["split"] == "test") & f["ts"].dt.hour.between(8, 19)].dropna(subset=["count_true"])
    return (f["yhat"] - f["count_true"]).abs().mean()


if __name__ == "__main__":
    rerun = "--rerun" in sys.argv
    occ, cap = load_series()
    occ = occ.dropna(subset=["split"])
    cal = load_calendar()
    spaces, _, occ_campus = load_campus()
    requests = make_requests(test_days(occ_campus))
    scorer = Scorer(spaces, occ_campus)

    rows, sims, recs = [], {}, {}
    for slug, label, source, k in SCENARIOS:
        try:
            fc, _ = forecasts_for(slug, source, k, occ, cap, rerun)
        except (FileNotFoundError, SystemExit, ValueError) as e:
            print(f"skip {label}: {e}")
            continue
        counts = pd.read_csv(OUT / f"{slug}_counts.csv").iloc[0]
        fc_campus = to_campus_time(fc, cal)
        recs[slug] = scorer.score(requests, fc_campus, "system")
        sims[slug] = simulate(spaces, fc_campus, occ_campus, policies={"soft_cautious": (True, True)},
                              sizes=OVERFLOW_SIZES, check=False, verbose=False)
        r = recs[slug]
        row = {"scenario": label, "count_MAE": counts["count_MAE"], "count_bias": counts["count_bias"],
               "forecast_MAE_30min": forecast_mae(fc, occ), "RSR_%": 100 * r["correct"].mean()}
        if "perfect" in recs:
            base = recs["perfect"].set_index("request")
            m = r.set_index("request").join(base, rsuffix="_perfect")
            row["agree_top1_%"] = 100 * (m["chosen"] == m["chosen_perfect"]).mean()
            row["agree_top3_%"] = 100 * np.mean([str(b) in str(t).split(";") for t, b in zip(m["top"], m["chosen_perfect"])])
        for n in OVERFLOW_SIZES:
            g = sims[slug][sims[slug]["students"] == n].set_index(["day", "hour", "seed"])["overflow"]
            row[f"overflow_{n}_%"] = 100 * g.mean()
            if slug != "perfect" and "perfect" in sims:
                b = sims["perfect"][sims["perfect"]["students"] == n].set_index(["day", "hour", "seed"])["overflow"]
                both = pd.concat([g, b], axis=1, keys=["s", "p"]).dropna()
                row[f"p_{n}"] = wilcoxon(both["s"], both["p"]).pvalue if (both["s"] != both["p"]).any() else 1.0
        rows.append(row)
        print(f"done: {label}  (count MAE {row['count_MAE']:.2f}, RSR {row['RSR_%']:.1f}%)", flush=True)

    table = pd.DataFrame(rows)
    table.round(4).to_csv(RESULTS / "end_to_end.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\nEnd-to-end results (paper Table XVII). p_N: Wilcoxon vs perfect counts, overflow with N students:")
    print(table.round(3).to_string(index=False))

    print("Saved results/end_to_end.csv. Fig. 17 (Step 41) is drawn by src/evaluation/make_figures.py")
