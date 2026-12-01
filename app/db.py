"""Shared helpers for every dashboard page: database (SQLite), simulated clock, levels and reservations.

All data lives in one SQLite file, app/bakante.db, which is committed to the repository so the
deployed app on Streamlit Community Cloud can read it. No database server is needed.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sqlite3
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(ROOT / "src" / "recommender"))
from recommend import recommend, pick_model, empty_reservations  # noqa: E402,F401

DB_PATH = Path(os.getenv("BAKANTE_DB", APP_DIR / "bakante.db"))
SOURCE = "det"            # the dashboard always uses forecasts made from camera-like (detector) counts
LIVE = os.getenv("BAKANTE_LIVE") == "1"   # Phase 10: real cameras, real clock, data refreshed every minute
TZ = "Asia/Manila"


# ---------- database ----------
def connect():
    """A new connection for each use; SQLite handles several readers and one writer at a time."""
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.execute("PRAGMA journal_mode=WAL")
    return con


@st.cache_resource
def _prepare_reservations_table():
    with connect() as con:
        con.execute("CREATE TABLE IF NOT EXISTS reservations (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "space_id TEXT, start_ts TEXT, end_ts TEXT, created_ts TEXT)")
    return True


def to_campus_time(df, cal):
    """Move each row's timestamp onto the shared campus calendar; drop rows with no campus day."""
    df = df.copy()
    df["source_date"] = df["ts"].dt.normalize()
    df = df.merge(cal[["space_id", "source_date", "campus_date", "split"]], on=["space_id", "source_date"])
    df["ts"] = df["campus_date"] + (df["ts"] - df["source_date"])
    return df.drop(columns=["source_date", "campus_date"])


def load_all():
    return _load_live() if LIVE else _load_replay()


@st.cache_resource(ttl=60, show_spinner=False)
def _load_live():
    """Live mode: the latest camera counts and forecasts, re-read at most once a minute for all users."""
    _prepare_reservations_table()
    con = connect()
    spaces = pd.read_sql("SELECT * FROM spaces ORDER BY space_id", con)
    for c in ["quiet", "outlets"]:
        spaces[c] = spaces[c].astype(bool)
    since = f"{pd.Timestamp.now(tz=TZ).tz_localize(None) - pd.Timedelta(days=14):%Y-%m-%d %H:%M:%S}"
    fc = pd.read_sql("SELECT space_id, ts, model, yhat, yhat_upper FROM forecasts WHERE model LIKE :m AND ts >= :s",
                     con, params={"m": f"%_{SOURCE}%", "s": since}, parse_dates=["ts"])
    occ = pd.read_sql("SELECT space_id, ts, count_true, count_detector FROM occupancy WHERE ts >= :s",
                      con, params={"s": since}, parse_dates=["ts"])
    con.close()
    fc["split"], occ["split"] = "live", "live"
    return spaces, fc, occ


@st.cache_resource(show_spinner="Loading occupancy data...")
def _load_replay():
    """One shared copy for all users: spaces, forecasts and occupancy, already on campus time."""
    _prepare_reservations_table()
    con = connect()
    cal = pd.read_sql("SELECT * FROM campus_calendar", con, parse_dates=["source_date", "campus_date"])
    spaces = pd.read_sql("SELECT * FROM spaces ORDER BY space_id", con)
    for c in ["quiet", "outlets"]:
        spaces[c] = spaces[c].astype(bool)
    fc = pd.read_sql("SELECT space_id, ts, model, yhat, yhat_upper FROM forecasts WHERE model LIKE :m",
                     con, params={"m": f"%_{SOURCE}%"}, parse_dates=["ts"])
    occ = pd.read_sql("SELECT space_id, ts, count_true, count_detector FROM occupancy", con, parse_dates=["ts"])
    con.close()
    fc, occ = to_campus_time(fc, cal), to_campus_time(occ, cal)
    return spaces, fc, occ


# ---------- simulated clock ----------
def _remember(widget_key, store_key):
    st.session_state[store_key] = st.session_state[widget_key]


def as_of_picker():
    """Sidebar control for the 'current' moment. The data are a historical replay, so the user picks it.
    In live mode the current moment is simply the real time."""
    if LIVE:
        st.sidebar.markdown("### Live")
        st.sidebar.caption("Counts from the room cameras, updated every minute. Reload the page to refresh.")
        return pd.Timestamp.now(tz=TZ).tz_localize(None).floor("min")
    _, fc, _ = load_all()
    days = [pd.Timestamp(d) for d in sorted(fc["ts"].dt.normalize().unique())]
    times = [pd.Timestamp(f"{h:02d}:{m:02d}").time() for h in range(7, 21) for m in (0, 15, 30, 45)]
    # Keep the chosen moment when the user moves between pages: the widget's own value is used while it
    # exists, and clock_day / clock_time restore it after a page change (Streamlit clears widget keys then)
    if "_day" not in st.session_state:
        st.session_state["_day"] = st.session_state.get("clock_day", days[-1])
    if "_time" not in st.session_state:
        st.session_state["_time"] = st.session_state.get("clock_time", times[12])     # 10:00 AM
    st.sidebar.markdown("### Simulated clock")
    day = st.sidebar.selectbox("Day", days, key="_day", format_func=lambda d: f"{d:%a, %b %d %Y}",
                               on_change=_remember, args=("_day", "clock_day"))
    t = st.sidebar.select_slider("Time", options=times, key="_time",
                                 format_func=lambda x: x.strftime("%I:%M %p").lstrip("0"),
                                 on_change=_remember, args=("_time", "clock_time"))
    st.session_state["clock_day"], st.session_state["clock_time"] = day, t
    return pd.Timestamp.combine(day.date(), t)


def as_of_banner(as_of):
    if LIVE:
        st.caption(f"🟢 Live: room cameras as of **{as_of:%a, %b %d, %I:%M %p}**. Only people counts are stored, "
                   "never images.")
        return
    st.caption(f"🕒 Showing the campus as of **{as_of:%a, %b %d, %I:%M %p}**. "
               "This is a replay of recorded public data, not a live feed.")


# ---------- levels ----------
LEVELS = [(0.5, "Available", "#2e7d32"), (0.8, "Moderately occupied", "#f9a825"),
          (1.0, "Nearly full", "#ef6c00"), (np.inf, "Full", "#c62828")]


def level(ratio):
    """Text label and colour for a share of capacity. Missing data is never shown as empty."""
    if ratio is None or pd.isna(ratio):
        return "No data", "#9e9e9e"
    for limit, label, colour in LEVELS:
        if ratio < limit:
            return label, colour
    return LEVELS[-1][1], LEVELS[-1][2]


# ---------- counts and forecasts ----------
def current_counts(occ, spaces, as_of):
    """Latest camera-like count at or before as_of (within 30 minutes), per space."""
    recent = occ[(occ["ts"] <= as_of) & (occ["ts"] > as_of - pd.Timedelta(minutes=30))]
    recent = recent.dropna(subset=["count_detector"]).sort_values("ts").groupby("space_id").tail(1)
    now = spaces.set_index("space_id").copy()
    now["count_now"] = recent.set_index("space_id")["count_detector"].round()
    now["ratio_now"] = now["count_now"] / now["capacity"]
    return now


def forecast_path(fc, space_id, as_of, hours_ahead=None):
    """Forecast for each future 15-minute slot, using the model chosen by lead time (as the recommender does)."""
    end = as_of.normalize() + pd.Timedelta(hours=22)
    if hours_ahead:
        end = min(end, as_of + pd.Timedelta(hours=hours_ahead))
    slots = pd.date_range(as_of.ceil("15min"), end, freq="15min", inclusive="left")
    if len(slots) == 0:
        return fc.iloc[0:0]
    want = pd.DataFrame({"ts": slots, "model": [pick_model((t - as_of).total_seconds() / 60, SOURCE) for t in slots]})
    f = fc[fc["space_id"] == space_id].merge(want, on=["ts", "model"])
    return f.sort_values("ts")


# ---------- soft reservations (shared by all users) ----------
def get_reservations():
    _prepare_reservations_table()
    with connect() as con:
        r = pd.read_sql("SELECT space_id, start_ts, end_ts FROM reservations", con)
    if r.empty:
        return empty_reservations()
    r["start_ts"], r["end_ts"] = pd.to_datetime(r["start_ts"]), pd.to_datetime(r["end_ts"])
    return r


def add_reservation(space_id, start, minutes=60):
    start = pd.Timestamp(start)
    _prepare_reservations_table()
    with connect() as con:
        con.execute("INSERT INTO reservations (space_id, start_ts, end_ts, created_ts) VALUES (:s, :a, :b, :c)",
                    {"s": space_id, "a": f"{start:%Y-%m-%d %H:%M:%S}",
                     "b": f"{start + pd.Timedelta(minutes=minutes):%Y-%m-%d %H:%M:%S}",
                     "c": f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}"})


def clear_reservations():
    _prepare_reservations_table()
    with connect() as con:
        con.execute("DELETE FROM reservations")
