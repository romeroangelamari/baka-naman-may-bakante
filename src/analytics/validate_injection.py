# src/analytics/validate_injection.py   (Step 25)
# Is the injected error realistic? CO2FISHEYE has both the true count and a real fisheye camera's count
# for the same moments. Inject YOLO26n's errors into CO2FISHEYE's true counts and compare them with the
# camera's real errors: MAE, bias and a Kolmogorov-Smirnov test, over 20 random seeds, both per reading
# and after the 15-minute median the system uses. Also saves the camera's errors for Step 40
# ("calibrated camera" scenario).
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage import RAW, RESULTS  # noqa: E402
from injection import LEVELS, add_levels, inject, make_pools  # noqa: E402
from inject_errors import detector_errors  # noqa: E402

SEEDS = range(1, 21)
NO_CAP = 10_000                                     # CO2FISHEYE's room size is not needed: no upper clip


def load_co2fisheye():
    files = sorted(glob.glob(str(RAW / "**" / "GT+Fisheye*.csv"), recursive=True))
    if not files:
        raise SystemExit("No 'GT+Fisheye day N.csv' files found under data/raw")
    parts = []
    for f in files:
        day = int(re.search(r"day\s*(\d+)", Path(f).name, re.I).group(1))
        d = pd.read_csv(f)
        d.columns = [c.strip() for c in d.columns]
        d = d.rename(columns={"Time stamp": "time", "Ground-truth people count": "gt", "Fisheye-camera count": "cam"})
        d["ts"] = pd.Timestamp("2000-01-01") + pd.Timedelta(days=day - 1) + pd.to_timedelta(d["time"].str.strip())
        d["day"] = day
        parts.append(d[["day", "ts", "gt", "cam"]].dropna())
    return pd.concat(parts, ignore_index=True).sort_values("ts").reset_index(drop=True)


def to_15min(d):
    q = d.set_index("ts").groupby("day")[["gt", "cam"]].resample("15min").median().dropna()
    return q.round().reset_index()


def compare(d, pools, label):
    real = (d["cam"] - d["gt"]).values
    rows = []
    for seed in SEEDS:
        sim = inject(d["gt"].values, NO_CAP, pools, np.random.default_rng(seed)) - d["gt"].values
        ks = ks_2samp(real, sim)
        rows.append({"seed": seed, "sim_MAE": np.abs(sim).mean(), "sim_bias": sim.mean(),
                     "KS_D": ks.statistic, "KS_p": ks.pvalue})
    r = pd.DataFrame(rows)
    return {"resolution": label, "n": len(d), "camera_MAE": np.abs(real).mean(), "camera_bias": real.mean(),
            "injected_MAE": r["sim_MAE"].mean(), "injected_bias": r["sim_bias"].mean(),
            "KS_D_median": r["KS_D"].median(), "KS_p_median": r["KS_p"].median(),
            "seeds_p_above_0.05": f"{(r['KS_p'] > 0.05).sum()}/{len(r)}"}


if __name__ == "__main__":
    pools = make_pools(detector_errors())
    d = load_co2fisheye()
    cam_err = add_levels(d, gt="gt", pred="cam")
    cam_err.to_csv(RESULTS / "co2fisheye_errors.csv", index=False)
    print(f"CO2FISHEYE: {d['day'].nunique()} days, {len(d)} readings, max {d['gt'].max():.0f} people")

    q = to_15min(d)
    table = pd.DataFrame([compare(d, pools, "per reading"), compare(q, pools, "15-minute median")])
    table.round(4).to_csv(RESULTS / "injection_validation.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nReal camera errors vs injected YOLO26n errors (20 seeds):")
    print(table.round(3).to_string(index=False))
    print("A KS p-value above 0.05 means the two error distributions are not significantly different.")

    # MAE and bias by crowd level at 15-minute resolution, real camera vs injected (paper Table XII)
    q_err = add_levels(q, gt="gt", pred="cam")
    sims = np.array([inject(q["gt"].values, NO_CAP, pools, np.random.default_rng(s)) - q["gt"].values for s in SEEDS])
    rows = []
    for lvl in LEVELS + ["All"]:
        m = np.ones(len(q), bool) if lvl == "All" else (q_err["level"] == lvl).values
        if not m.any():
            continue
        rows.append({"level": lvl, "intervals": int(m.sum()),
                     "real_MAE": np.abs(q_err["e"].values[m]).mean(), "simulated_MAE": np.abs(sims[:, m]).mean(),
                     "real_bias": q_err["e"].values[m].mean(), "simulated_bias": sims[:, m].mean()})
    lv = pd.DataFrame(rows)
    lv.round(3).to_csv(RESULTS / "injection_validation_levels.csv", index=False)
    print("\nReal and simulated camera errors by crowd level, 15-minute medians (paper Table XII):")
    print(lv.round(2).to_string(index=False))
