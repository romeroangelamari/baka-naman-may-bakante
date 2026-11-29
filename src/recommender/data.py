# src/recommender/data.py
# Loads rooms, forecasts and counts for Phases 5 and 6, already moved onto the shared campus calendar.
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage import connect  # noqa: E402


def get_engine():
    return connect()


def to_campus_time(df, cal):
    """Move each row's timestamp onto the shared campus calendar; drop rows with no campus day."""
    df = df.copy()
    df["source_date"] = df["ts"].dt.normalize()
    df = df.merge(cal[["space_id", "source_date", "campus_date", "split"]], on=["space_id", "source_date"])
    df["ts"] = df["campus_date"] + (df["ts"] - df["source_date"])
    return df.drop(columns=["source_date", "campus_date"])


def load_calendar(con=None):
    con = con or get_engine()
    return pd.read_sql("SELECT * FROM campus_calendar", con, parse_dates=["source_date", "campus_date"])


def load_campus(engine=None):
    con = engine or get_engine()
    cal = load_calendar(con)
    spaces = pd.read_sql("SELECT * FROM spaces ORDER BY space_id", con)
    for c in ["quiet", "outlets"]:
        spaces[c] = spaces[c].astype(bool)
    fc = pd.read_sql("SELECT * FROM forecasts", con, parse_dates=["ts"])
    occ = pd.read_sql("SELECT space_id, ts, count_true, count_detector FROM occupancy", con, parse_dates=["ts"])
    return spaces, to_campus_time(fc, cal), to_campus_time(occ, cal)
