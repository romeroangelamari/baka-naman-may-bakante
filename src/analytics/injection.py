# src/analytics/injection.py
# Error injection, as functions, so inject_errors.py (Step 25), validate_injection.py (Step 25) and
# end_to_end.py (Step 40) all use the same code.
#   0-5 people:  add a measured counting error (people)       e.g. true 3, error +1 -> 4
#   6+ people:   multiply by a measured detection ratio       e.g. true 20, ratio 0.85 -> 17
# Small rooms get absolute errors because a ratio is unstable near zero; crowded rooms get ratios
# because YOLO misses a share of the people when they overlap.
import numpy as np
import pandas as pd

LEVELS = ["0-5", "6-15", "16+"]


def add_levels(err, gt="gt", pred="pred"):
    """err needs columns gt and pred. Adds e (error), ratio (pred/gt) and level."""
    err = err.copy()
    err["e"] = err[pred] - err[gt]
    err["ratio"] = np.where(err[gt] > 0, err[pred] / err[gt].clip(lower=1), np.nan)
    err["level"] = pd.cut(err[gt], bins=[-1, 5, 15, 10_000], labels=LEVELS)
    return err


def make_pools(err):
    """The measured errors to draw from: absolute errors for 0-5 people, ratios for 6-15 and 16+.
    A level with no frames borrows from the next lower level."""
    pools = {"0-5": err.loc[err["level"] == "0-5", "e"].values.astype(float)}
    last = None
    for lvl in ["6-15", "16+"]:
        r = err.loc[err["level"] == lvl, "ratio"].dropna().values.astype(float)
        pools[lvl] = r if len(r) else last
        last = pools[lvl]
    if pools["6-15"] is None:
        raise ValueError("No frames with more than 5 people: cannot build ratio pools")
    return pools


def pool_summary(err):
    return err.groupby("level", observed=True).agg(frames=("e", "size"), mean_gt=("gt", "mean"),
                                                   mean_error=("e", "mean"), mae=("e", lambda x: x.abs().mean()),
                                                   median_ratio=("ratio", "median"))


def inject(values, capacity, pools, rng, k=1.0):
    """values: true counts (array or Series, NaN = no data). Returns detector-like counts.
    k scales the error: e_k = k*e and r_k = 1 - k*(1 - r). k=1 is the measured detector, k=2 twice as bad."""
    x = np.asarray(values, dtype=float)
    out = np.full(len(x), np.nan)
    ok = ~np.isnan(x)
    for i in np.flatnonzero(ok):                     # one draw per interval, in time order
        v = x[i]
        if v <= 5:
            out[i] = v + k * rng.choice(pools["0-5"])
        elif v <= 15:
            out[i] = v * (1 - k * (1 - rng.choice(pools["6-15"])))
        else:
            out[i] = v * (1 - k * (1 - rng.choice(pools["16+"])))
    return np.clip(np.round(out), 0, capacity)
