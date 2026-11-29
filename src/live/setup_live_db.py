# src/live/setup_live_db.py
# Creates app/live.db (separate from the replay database) and adds the real pilot rooms.
# Edit ROOMS, then run once:   python src/live/setup_live_db.py
import sqlite3
import sys

sys.path.insert(0, "src/analytics")
from create_db import create  # noqa: E402

DB = "app/live.db"
ROOMS = [
    # space_id, name, source, capacity (seats), use_type, quiet (1/0), outlets (1/0), x, y (map position)
    ("L1", "Pilot study room", "ESP32-CAM", 30, "Individual", 1, 1, 3, 3),
    ("L2", "Pilot group room", "ESP32-CAM", 12, "Group", 0, 1, 8, 3),
]

create(DB)
with sqlite3.connect(DB) as con:
    con.executemany("INSERT OR REPLACE INTO spaces VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", ROOMS)
    con.execute("CREATE TABLE IF NOT EXISTS live_counts (space_id TEXT, ts TEXT, people INTEGER, "
                "seconds REAL, PRIMARY KEY (space_id, ts))")
    print(con.execute("SELECT space_id, name, capacity FROM spaces").fetchall())
print(f"{DB} is ready. Give each camera the space_id of its room.")
