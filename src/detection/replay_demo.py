# src/detection/replay_demo.py   (Step 26)
# Runs YOLO26n (1280 px, its validated threshold) on one recorded CEPDOF test video and saves the counts
# for the dashboard's "Recorded CEPDOF replay" tab: one frame every 10 s of replay time, with some boxed frames.
# Writes straight into app/demo/, together with detector.json (model, input size and the validated
# threshold), which the Camera demo page reads, so nothing has to be copied or typed by hand.
import json
import os

import cv2
import pandas as pd
from ultralytics import YOLO

from frames import load_frames

SEQUENCE = None          # None = the first CEPDOF test video; or write its name, e.g. "irfilter"
EVERY = 10               # use every 10th frame
SAVE_EVERY = 20          # save a boxed picture for every 20th used frame
OUT = "app/demo"

if __name__ == "__main__":
    frames = load_frames("test")
    frames = frames[frames["dataset"] == "cepdof"]
    seq = SEQUENCE or sorted(frames["sequence"].unique())[0]
    frames = frames[frames["sequence"] == seq].sort_values("frame").iloc[::EVERY].reset_index(drop=True)
    thr = pd.read_csv("results/best_thresholds.csv")
    conf = float(thr[(thr["model"] == "yolo26n.pt") & (thr["imgsz"] == 1280)]["threshold"].iloc[0])
    os.makedirs(f"{OUT}/frames", exist_ok=True)
    model = YOLO("yolo26n.pt")
    rows = []
    start = pd.Timestamp("2021-11-15 08:00:00")
    for i, f in frames.iterrows():
        r = model.predict(f["image_path"], imgsz=1280, conf=conf, classes=[0], verbose=False)[0]
        saved = ""
        if i % SAVE_EVERY == 0:
            saved = f"frames/{seq}_{i:05d}.jpg"                       # relative to app/demo
            cv2.imwrite(f"{OUT}/{saved}", r.plot(labels=False, conf=False, line_width=2))
        rows.append({"frame": f["frame"], "ts": start + pd.Timedelta(seconds=10 * i), "gt": f["gt"],
                     "pred": len(r.boxes), "saved_frame": saved})
    d = pd.DataFrame(rows)
    d.to_csv(f"{OUT}/demo_counts.csv", index=False)
    m = d.set_index("ts")[["gt", "pred"]].resample("1min").median().reset_index()
    m.to_csv(f"{OUT}/demo_per_minute.csv", index=False)
    json.dump({"model": "yolo26n.pt", "imgsz": 1280, "conf": conf, "sequence": seq},
              open(f"{OUT}/detector.json", "w"), indent=2)
    print(f"{seq}: {len(d)} frames, MAE per frame {(d['pred'] - d['gt']).abs().mean():.2f}, "
          f"per minute {(m['pred'] - m['gt']).abs().mean():.2f}. Saved to {OUT}/ (threshold {conf}).")
