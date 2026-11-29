"""Tests for the error injection and the fast ranking used in the crowd simulation."""
import numpy as np
import pandas as pd

from helpers import DAY, at, forecasts, spaces
from injection import inject
from recommend import empty_reservations, filter_spaces, recommend, reserve
from simulate import MAX_SLOTS, RESERVE_SLOTS, fast_pick, slot_tables

POOLS = {"0-5": np.array([-1.0, 0.0, 1.0]), "6-15": np.array([0.8, 0.9]), "16+": np.array([0.7])}


def test_injection_keeps_missing_values_and_limits():
    x = np.array([np.nan, 0, 3, 10, 30, 80])
    out = inject(x, 40, POOLS, np.random.default_rng(1))
    assert np.isnan(out[0]) and not np.isnan(out[1:]).any()
    assert out[1:].min() >= 0 and out[1:].max() <= 40              # never negative, never above capacity
    assert np.all(out[1:] == np.round(out[1:]))                 # whole people


def test_injection_is_reproducible_and_scales():
    x = np.arange(0, 40, dtype=float)
    a = inject(x, 50, POOLS, np.random.default_rng(42))
    b = inject(x, 50, POOLS, np.random.default_rng(42))
    assert np.array_equal(a, b)                                  # same seed, same series
    assert np.array_equal(inject(x, 50, POOLS, np.random.default_rng(3), k=0), x)    # k=0: no error
    big = inject(np.full(20, 30.0), 50, POOLS, np.random.default_rng(0), k=2)
    assert np.all(big == np.round(30 * (1 - 2 * 0.3)))          # ratio 0.7 doubled: 1 - 2(1 - 0.7)


def test_fast_ranking_matches_recommend():
    sp = spaces()
    fc = forecasts({"A": 4, "B": 15, "C": 6, "D": 20})
    as_of = at(10)
    tables = slot_tables(sp, fc, as_of)
    cap = sp["capacity"].to_numpy(float)
    res, reserved = empty_reservations(), np.zeros((len(sp), MAX_SLOTS))
    for i, (act, quiet, outlets) in enumerate([("individual", False, False), ("group", False, True)] * 15):
        r = recommend(sp, fc, res, as_of, as_of, as_of + pd.Timedelta(hours=1), act, quiet, outlets)
        elig = sp["space_id"].isin(filter_spaces(sp, act, quiet)["space_id"]).to_numpy()
        pref = (outlets & sp["outlets"].to_numpy()).astype(int) + (quiet & sp["quiet"].to_numpy()).astype(int)
        k = fast_pick(tables, cap, pref, elig, reserved, 4, True)
        assert sp["space_id"].iloc[k] == r["space_id"].iloc[0]
        res = reserve(res, r["space_id"].iloc[0], as_of)
        reserved[k, :RESERVE_SLOTS] += 1
