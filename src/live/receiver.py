# src/live/receiver.py
# Receives one JPEG per room per minute from each ESP32-CAM, counts the people with YOLO26n,
# stores ONLY the number (the picture is discarded), and answers with the count.
# Run on the always-on computer:   python src/live/receiver.py
import os
import sqlite3
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from ultralytics import YOLO

DB_PATH = Path(os.getenv("BAKANTE_DB", "app/live.db"))
TOKEN = os.getenv("LIVE_TOKEN", "")           # shared secret; the cameras send it in the X-Token header
CONF = float(os.getenv("LIVE_CONF", "0.25"))   # set to your validated YOLO26n threshold (Step 14)
IMG_SIZE = int(os.getenv("LIVE_IMGSZ", "1280"))
TZ = "Asia/Manila"

if not TOKEN:
    sys.exit("Set LIVE_TOKEN first, for example:  $env:LIVE_TOKEN = \"a-long-random-text\"")

model = YOLO("app/yolo26n.pt" if Path("app/yolo26n.pt").exists() else "yolo26n.pt")
with sqlite3.connect(DB_PATH) as con:
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS live_counts (space_id TEXT, ts TEXT, people INTEGER, "
                "seconds REAL, PRIMARY KEY (space_id, ts))")
    known = {r[0] for r in con.execute("SELECT space_id FROM spaces")}
print(f"Receiver ready for spaces {sorted(known)}; database {DB_PATH}")

app = FastAPI(title="Baka Naman May Bakante camera receiver")


@app.get("/health")
def health():
    return {"ok": True, "spaces": sorted(known)}


@app.post("/upload/{space_id}")
async def upload(space_id: str, request: Request, x_token: str = Header(default="")):
    if x_token != TOKEN:
        raise HTTPException(status_code=401, detail="wrong token")
    if space_id not in known:
        raise HTTPException(status_code=404, detail=f"unknown space {space_id}; add it to the spaces table")
    data = await request.body()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="the body is not a JPEG image")
    t0 = time.perf_counter()
    r = model.predict(img, imgsz=IMG_SIZE, conf=CONF, classes=[0], max_det=300, verbose=False)[0]
    people, secs = len(r.boxes), time.perf_counter() - t0
    del img, data                                   # the picture is never saved
    ts = pd.Timestamp.now(tz=TZ).tz_localize(None).floor("min")
    with sqlite3.connect(DB_PATH, timeout=30) as con:
        con.execute("INSERT OR REPLACE INTO live_counts VALUES (?, ?, ?, ?)",
                    (space_id, f"{ts:%Y-%m-%d %H:%M:%S}", people, round(secs, 3)))
    return {"space_id": space_id, "ts": f"{ts:%Y-%m-%d %H:%M}", "people": people}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("LIVE_PORT", "8000")))
