# src/storage.py
# One place for the database and the project folders. Every script imports this.
# The database is a single SQLite file (built into Python): no server, no password.
import os
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]           # the project folder
DB_PATH = Path(os.getenv("BAKANTE_DB", ROOT / "app" / "bakante.db"))
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
for folder in (PROCESSED, RESULTS, RESULTS / "figures"):
    folder.mkdir(parents=True, exist_ok=True)

TS_FORMAT = "%Y-%m-%d %H:%M:%S"                      # one text format for every timestamp
SEED = 42


def connect():
    """Open the database. Use it as `with connect() as con:` so changes are saved."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.execute("PRAGMA journal_mode=WAL")
    return con


def ts_text(series):
    """Timestamps -> text in TS_FORMAT, the way they are stored in the database."""
    return series.dt.strftime(TS_FORMAT)
