# src/recommender/rsr.py   (Steps 37 and 39)
# Recommendation success rate (RSR): 500 random requests on the test days. A recommendation is correct
# if the room's TRUE peak occupancy during the stay is within 5 points of the emptiest eligible room.
# Compares the system with simpler policies (McNemar's exact test) and checks the tie tolerance.
#   python src/recommender/rsr.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage import RESULTS, SEED  # noqa: E402
from data import load_campus  # noqa: E402
from recommend import empty_reservations, filter_spaces, recommend  # noqa: E402

N_REQUESTS = 500
LEADS = [0, 15, 30, 60, 120]                 # minutes between asking and the start of the stay
ACTIVITIES = ["individual", "group", "online class"]
BAND = 0.05                                  # "correct" = within 5 points of the best possible room
TIES = [0.02, 0.05, 0.10]                    # Step 39: tie tolerance check
DAY_START, LAST_START = 8, 17.75             # stays start between 8:00 AM and 5:45 PM


def test_days(occ, all_rooms=False):
    """Campus days that are test days for at least one room. all_rooms=True keeps only the days on
    which every room has data (used by the crowd simulation)."""
    days = occ.loc[occ["split"] == "test", "ts"].dt.normalize().unique()
    if all_rooms:
        have = occ.dropna(subset=["count_true"]).groupby(occ["ts"].dt.normalize())["space_id"].nunique()
        days = [d for d in days if have.get(d, 0) == occ["space_id"].nunique()]
    return sorted(days)


def make_requests(days, n=N_REQUESTS, seed=SEED):
    rng = np.random.default_rng(seed)
    n_starts = int((LAST_START - DAY_START) * 4) + 1             # 40 start times, 15 minutes apart
    rows = []
    for i in range(n):
        day = pd.Timestamp(days[rng.integers(len(days))])
        start = day + pd.Timedelta(hours=DAY_START) + pd.Timedelta(minutes=15 * int(rng.integers(n_starts)))
        length = 15 * int(rng.integers(4, 13))                   # 1 to 3 hours
        lead = int(rng.choice(LEADS))
        rows.append({"request": i, "as_of": start - pd.Timedelta(minutes=lead), "start": start,
                     "end": start + pd.Timedelta(minutes=length), "lead": lead,
                     "activity": str(rng.choice(ACTIVITIES)), "want_quiet": bool(rng.random() < 0.3),
                     "want_outlets": bool(rng.random() < 0.5)})
    return pd.DataFrame(rows)


def true_peaks(truth, cap, ids, start, end):
    """True peak share of capacity per room during the stay (rooms with data for at least half of it)."""
    w = truth.loc[(truth.index >= start) & (truth.index < end), [i for i in ids if i in truth.columns]]
    enough = w.notna().sum() >= 0.5 * max(len(w), 1)
    return (w.loc[:, enough].max() / cap[w.columns[enough]]).dropna()


class Scorer:
    """Holds the true counts and the static ranking, then scores any policy on the same requests."""

    def __init__(self, spaces, occ):
        self.spaces = spaces
        self.cap = spaces.set_index("space_id")["capacity"]
        self.truth = occ.pivot_table(index="ts", columns="space_id", values="count_true")
        train = occ[(occ["split"] == "train") & occ["ts"].dt.hour.between(8, 19)]
        self.static = (train.groupby("space_id")["count_detector"].mean() / self.cap).sort_values()

    def eligible(self, q):
        ids = filter_spaces(self.spaces, q.activity, q.want_quiet)["space_id"].tolist()
        return true_peaks(self.truth, self.cap, ids, q.start, q.end)

    def score(self, requests, fc, policy="system", tie=0.05, seed=SEED):
        """policy: system (cautious, detector), point (plain forecast), true (cautious, true counts),
        random (any eligible room) or static (the eligible room least used on training days)."""
        rng = np.random.default_rng(seed)
        by_day = {d: f for d, f in fc.groupby(fc["ts"].dt.normalize())} if fc is not None else {}
        none = empty_reservations()
        rows = []
        for q in requests.itertuples():
            peaks = self.eligible(q)
            if len(peaks) < 2:
                continue                                         # nothing to choose between
            best = peaks.min()
            if policy == "random":
                top = list(rng.permutation(peaks.index.to_numpy())[:3])        # 3 random eligible rooms
            elif policy == "static":
                top = [s for s in self.static.index if s in peaks.index][:3]
            else:
                src = "true" if policy == "true" else "det"
                f = by_day.get(q.start.normalize(), fc.iloc[0:0])
                r = recommend(self.spaces[self.spaces["space_id"].isin(peaks.index)], f, none, q.as_of, q.start,
                              q.end, q.activity, q.want_quiet, q.want_outlets, tie=tie,
                              cautious=(policy != "point"), src=src)
                top = r["space_id"].tolist() if len(r) else []
            ok = [peaks.get(s, np.inf) <= best + BAND + 1e-9 for s in top]
            space = bool(top) and peaks.get(top[0], np.inf) < 1.0            # the top room never filled up
            rows.append({"request": q.request, "lead": q.lead, "eligible": len(peaks), "policy": policy,
                         "tie": tie, "chosen": top[0] if top else None, "top": ";".join(top), "correct": bool(ok and ok[0]),
                         "top3": any(ok), "had_space": space})
        return pd.DataFrame(rows)


def mcnemar(a, b):
    """Exact McNemar test on paired correct/incorrect results (same requests)."""
    m = a.merge(b, on="request", suffixes=("_a", "_b"))
    only_a = int((m["correct_a"] & ~m["correct_b"]).sum())
    only_b = int((~m["correct_a"] & m["correct_b"]).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p


def summarize(runs):
    rows = []
    for (policy, tie), g in runs.groupby(["policy", "tie"], sort=False):
        k, n = int(g["correct"].sum()), len(g)
        ci = binomtest(k, n).proportion_ci(method="wilson") if n else None
        rows.append({"policy": policy, "tie": tie, "requests": n, "RSR_%": 100 * k / n,
                     "CI95_low_%": 100 * ci.low, "CI95_high_%": 100 * ci.high, "top3_%": 100 * g["top3"].mean(),
                     "top_had_space_%": 100 * g["had_space"].mean()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    spaces, fc, occ = load_campus()
    fc = fc[fc["split"].isin(["val", "test"])]
    requests = make_requests(test_days(occ))
    sc = Scorer(spaces, occ)
    runs = {p: sc.score(requests, fc, p) for p in ["system", "point", "true", "random", "static"]}
    ties = [sc.score(requests, fc, "system", tie=t) if t != 0.05 else runs["system"] for t in TIES]
    allruns = pd.concat(list(runs.values()) + [t for t in ties if t is not runs["system"]], ignore_index=True)
    allruns.to_csv(RESULTS / "rsr_requests.csv", index=False)

    summary = summarize(allruns)
    summary.round(2).to_csv(RESULTS / "rsr_summary.csv", index=False)
    names = {"system": "System (cautious forecast, camera counts)", "point": "Plain forecast (yhat)",
             "true": "Cautious forecast, perfect counts", "random": "Random eligible room",
             "static": "Static least-used room"}
    pd.set_option("display.width", 200)
    main = summary[summary["tie"] == 0.05].assign(policy=lambda d: d["policy"].map(names))
    print(f"RSR on {len(runs['system'])} scored requests (of {len(requests)}; the rest had fewer than 2 eligible rooms):")
    print(main.drop(columns="tie").round(1).to_string(index=False))

    tests = []
    for p in ["point", "true", "random", "static"]:
        a, b, pv = mcnemar(runs["system"], runs[p])
        tests.append({"system_vs": names[p], "only_system_correct": a, "only_other_correct": b, "p_value": pv})
    tests = pd.DataFrame(tests)
    tests.to_csv(RESULTS / "rsr_mcnemar.csv", index=False)
    print("\nMcNemar's exact test, system vs each policy:")
    print(tests.round(4).to_string(index=False))

    print("\nStep 39, tie tolerance (system policy):")
    print(summary[summary["policy"] == "system"][["tie", "RSR_%", "top3_%"]].round({"RSR_%": 1, "top3_%": 1})
          .to_string(index=False))
    by_lead = runs["system"].groupby("lead")["correct"].agg(["size", "mean"]).rename(columns={"mean": "RSR"})
    print("\nSystem RSR by lead time (minutes ahead):")
    print(by_lead.round(3).to_string())
