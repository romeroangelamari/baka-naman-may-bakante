# src/analytics/create_db.py   (Steps 20-21)
# Creates the SQLite database app/bakante.db with its tables and the six virtual study spaces.
# Safe to run again: it never deletes data, and it refreshes the spaces table.
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage import DB_PATH, connect  # noqa: E402

SCHEMA = """
CREATE TABLE IF NOT EXISTS spaces (
  space_id TEXT PRIMARY KEY,            -- S1 ... S6
  name TEXT, source TEXT, capacity INTEGER,
  use_type TEXT, quiet INTEGER, outlets INTEGER,
  x REAL, y REAL                        -- position on the occupancy map
);
CREATE TABLE IF NOT EXISTS occupancy (
  space_id TEXT, ts TIMESTAMP, count_true REAL, count_detector REAL,
  PRIMARY KEY (space_id, ts)
);
CREATE TABLE IF NOT EXISTS forecasts (
  space_id TEXT, ts TIMESTAMP, model TEXT,
  yhat REAL, yhat_lower REAL, yhat_upper REAL,
  PRIMARY KEY (space_id, ts, model)
);
CREATE TABLE IF NOT EXISTS reservations (
  id INTEGER PRIMARY KEY AUTOINCREMENT, space_id TEXT,
  start_ts TEXT, end_ts TEXT, created_ts TEXT
);
CREATE TABLE IF NOT EXISTS campus_calendar (
  space_id TEXT, source_date TIMESTAMP, campus_date TIMESTAMP, split TEXT
);
"""

# The six virtual study spaces (paper Table VII). Capacities: ROBOD paper (S1-S3), SDU paper (S4-S6).
# Use type, quiet and outlets are assigned for the simulation; x, y place each room on the dashboard map.
SPACES = [
    # space_id, name, source room, capacity, use_type, quiet, outlets, x, y
    ("S1", "Library", "ROBOD Room 4", 20, "Individual", 1, 1, 2, 2),
    ("S2", "Large lecture room", "ROBOD Room 1", 40, "Group", 0, 1, 6, 2),
    ("S3", "Small lecture room", "ROBOD Room 2", 24, "Individual or group", 0, 0, 9, 2),
    ("S4", "Lecture room", "SDU room 1", 84, "Group", 0, 1, 2, 5),
    ("S5", "Study zone 1", "SDU room 2", 32, "Individual", 1, 1, 6, 5),
    ("S6", "Study zone 2", "SDU room 3", 32, "Group", 0, 0, 9, 5),
]


def create(path=DB_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as con:
        con.executescript(SCHEMA)
        return [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
                if r[0] != "sqlite_sequence"]


if __name__ == "__main__":
    tables = create()
    with connect() as con:
        con.executemany("INSERT OR REPLACE INTO spaces VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", SPACES)
        n = con.execute("SELECT COUNT(*) FROM spaces").fetchone()[0]
    print(f"Database: {DB_PATH}")
    print("Tables:", ", ".join(tables))
    print(f"Spaces: {n}")
