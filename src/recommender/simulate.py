# src/recommender/simulate.py   (Step 38)
# Many students at once: 25, 50, 100 and 200 students ask for a room at the same moment (10 AM, 1 PM, 3 PM)
# on every test day with data for all six rooms, 5 random seeds. A student "overflows" if, on arrival, the recommended room already
# holds as many people as it has seats (real occupants plus students sent there before).
# Policies: soft reservations vs greedy (no reservations), each with the cautious and the plain forecast.
#   python src/recommender/simulate.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage import RESULTS  # noqa: E402
from data import load_campus  # noqa: E402
from recommend import empty_reservations, filter_spaces, pick_model, recommend, reserve  # noqa: E402
from rsr import ACTIVITIES, test_days  # noqa: E402

STUDENTS = [25, 50, 100, 200]
HOURS = [10, 13, 15]
SEEDS = range(1, 6)
POLICIES = {"soft_cautious": (True, True), "soft_plain": (True, False),
            "greedy_cautious": (False, True), "greedy_plain": (False, False)}   # (reserve?, cautious?)
TIE = 0.05
MAX_SLOTS = 12                                   # longest stay: 3 hours
RESERVE_SLOTS = 4                                # a soft reservation lasts 1 hour


def gini(x):
    x = np.sort(np.asarray(x, float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return (2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())


def slot_tables(spaces, fc_day, as_of, src="det"):
    """Forecasts for the next 3 hours as two arrays (rooms x 15-min slots): cautious and plain.
    Each slot uses the model for its lead time, exactly as recommend() does."""
    slots = pd.date_range(as_of, periods=MAX_SLOTS, freq="15min")
    want = pd.DataFrame({"ts": slots, "model": [pick_model((t - as_of).total_seconds() / 60, src) for t in slots]})
    f = fc_day.merge(want, on=["ts", "model"])
    tables = {}
    for col, name in [("yhat_upper", True), ("yhat", False)]:
        t = f.pivot_table(index="space_id", columns="ts", values=col).reindex(index=spaces["space_id"], columns=slots)
        tables[name] = t.to_numpy(float)
    return tables


def fast_pick(tables, cap, pref, eligible, reserved, n_slots, cautious, tie=TIE):
    """Same ranking as recommend(), on arrays, for speed. Returns the index of the top room or -1."""
    exp = tables[cautious][:, :n_slots]
    have = ~np.isnan(exp)
    n_have = have.sum(axis=1)
    cand = eligible & (n_have >= 0.5 * n_slots)
    if not cand.any():
        return -1
    por = (np.nan_to_num(exp) + reserved[:, :n_slots]) / cap[:, None]
    ppor = np.where(have, por, -np.inf).max(axis=1)                 # peak over the slots with a forecast
    apor = np.where(have, por, 0).sum(axis=1) / np.maximum(n_have, 1)
    if (cand & (ppor < 1.0)).any():
        cand = cand & (ppor < 1.0)                 # never suggest a full room if another exists
    idx = np.flatnonzero(cand)
    order = np.lexsort((-pref[idx], apor[idx], np.floor(ppor[idx] / tie)))
    return idx[order[0]]


def students(n, rng):
    return pd.DataFrame({"minutes": 15 * rng.integers(4, 13, n), "activity": rng.choice(ACTIVITIES, n),
                         "want_quiet": rng.random(n) < 0.3, "want_outlets": rng.random(n) < 0.5})


def run_batch(spaces, tables, now_count, crowd, reserve_on, cautious):
    """Send a crowd of students one after another. Returns overflow share and how students spread."""
    cap = spaces["capacity"].to_numpy(float)
    reserved = np.zeros((len(spaces), MAX_SLOTS))
    sent = np.zeros(len(spaces))
    over = 0
    for s in crowd.itertuples():
        elig = spaces["space_id"].isin(filter_spaces(spaces, s.activity, s.want_quiet)["space_id"]).to_numpy()
        pref = (s.want_outlets & spaces["outlets"].to_numpy()).astype(int) + (s.want_quiet & spaces["quiet"].to_numpy()).astype(int)
        k = fast_pick(tables, cap, pref, elig, reserved, s.minutes // 15, cautious)
        if k < 0:
            continue
        if now_count[k] + sent[k] >= cap[k]:
            over += 1                              # no free seat when this student arrives
        sent[k] += 1
        if reserve_on:
            reserved[k, :RESERVE_SLOTS] += 1
    load = (now_count + sent) / cap                  # each room's fill level after the crowd arrived
    return {"overflow": over / len(crowd), "rooms_used": int((sent > 0).sum()),
            "fullest": load.max(), "gini": gini(load)}


def check_fast_pick(spaces, fc_day, as_of, tables, rng, n=60):
    """fast_pick must give the same top room as recommend(), with and without reservations."""
    cap = spaces["capacity"].to_numpy(float)
    res, reserved, same = empty_reservations(), np.zeros((len(spaces), MAX_SLOTS)), 0
    crowd = students(n, rng)
    for s in crowd.itertuples():
        r = recommend(spaces, fc_day, res, as_of, as_of, as_of + pd.Timedelta(minutes=int(s.minutes)), s.activity,
                      s.want_quiet, s.want_outlets, tie=TIE)
        elig = spaces["space_id"].isin(filter_spaces(spaces, s.activity, s.want_quiet)["space_id"]).to_numpy()
        pref = (s.want_outlets & spaces["outlets"].to_numpy()).astype(int) + (s.want_quiet & spaces["quiet"].to_numpy()).astype(int)
        k = fast_pick(tables, cap, pref, elig, reserved, s.minutes // 15, True)
        top = r["space_id"].iloc[0] if len(r) else None
        same += (top == (spaces["space_id"].iloc[k] if k >= 0 else None))
        if top is not None:
            res = reserve(res, top, as_of)
            reserved[spaces.index[spaces["space_id"] == top][0], :RESERVE_SLOTS] += 1
    return same, n


def simulate(spaces, fc, occ, policies=POLICIES, sizes=STUDENTS, check=True, verbose=True):
    spaces = spaces.reset_index(drop=True)
    truth = occ.pivot_table(index="ts", columns="space_id", values="count_true").reindex(columns=spaces["space_id"])
    by_day = {d: f for d, f in fc.groupby(fc["ts"].dt.normalize())}
    rows, checked = [], [0, 0]
    for di, day in enumerate(test_days(occ, all_rooms=True)):
        day = pd.Timestamp(day)
        for hour in HOURS:
            as_of = day + pd.Timedelta(hours=hour)
            if as_of not in truth.index or day not in by_day:
                continue
            now = truth.loc[as_of].fillna(0).to_numpy(float)
            tables = slot_tables(spaces, by_day[day], as_of)
            if check and checked[1] < 600:
                a, b = check_fast_pick(spaces, by_day[day], as_of, tables, np.random.default_rng([di, hour]))
                checked[0] += a; checked[1] += b
            for n in sizes:
                for seed in SEEDS:
                    crowd = students(n, np.random.default_rng([seed, n, di, hour]))   # same crowd for every policy
                    for name, (reserve_on, cautious) in policies.items():
                        rows.append({"day": day.date(), "hour": hour, "students": n, "seed": seed, "policy": name,
                                     **run_batch(spaces, tables, now, crowd, reserve_on, cautious)})
    if verbose and check:
        print(f"Check: fast ranking matched recommend() for {checked[0]} of {checked[1]} students")
    return pd.DataFrame(rows)


def paired_test(runs, a, b):
    rows = []
    for n, g in runs.groupby("students"):
        p = g.pivot_table(index=["day", "hour", "seed"], columns="policy", values="overflow")
        d = p[a] - p[b]
        pv = wilcoxon(p[a], p[b]).pvalue if (d != 0).any() else 1.0
        rows.append({"students": n, "a": a, "b": b, f"overflow_{a}_%": 100 * p[a].mean(),
                     f"overflow_{b}_%": 100 * p[b].mean(), "runs": len(p), "p_value": pv})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    spaces, fc, occ = load_campus()
    fc = fc[fc["split"].isin(["val", "test"])]
    runs = simulate(spaces, fc, occ)
    runs.to_csv(RESULTS / "simulation_runs.csv", index=False)
    summary = runs.groupby(["students", "policy"])[["overflow", "rooms_used", "fullest", "gini"]].mean().reset_index()
    summary["overflow_%"] = 100 * summary.pop("overflow")
    summary.round(3).to_csv(RESULTS / "simulation_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"{len(runs) // len(POLICIES)} crowds per policy. Share of students sent to an already-full room (%):")
    print(summary.pivot(index="students", columns="policy", values="overflow_%").round(2).to_string())
    for col, title in [("fullest", "Fill level of the fullest room"), ("gini", "Gini of room fill levels"),
                       ("rooms_used", "Rooms used per crowd")]:
        print(f"\n{title}:")
        print(summary.pivot(index="students", columns="policy", values=col).round(2).to_string())

    tests = pd.concat([paired_test(runs, "soft_cautious", "greedy_cautious"),
                       paired_test(runs, "soft_cautious", "soft_plain")], ignore_index=True)
    tests.to_csv(RESULTS / "simulation_wilcoxon.csv", index=False)
    print("\nWilcoxon signed-rank tests on overflow (paired crowds):")
    for (a, b), g in tests.groupby(["a", "b"], sort=False):
        print(f"  {a} vs {b}: " + ", ".join(f"{int(r.students)} students p={r.p_value:.4f}" for r in g.itertuples()))
