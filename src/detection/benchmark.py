# src/detection/benchmark.py   (Steps 13 and 17)
# Runs every model ONCE per split and input size at a low confidence (0.10) and saves the confidence
# of every person box. The threshold sweep (Step 14) and the test scores (Step 17) are then computed
# from this file in seconds, instead of running the models again for every threshold.
#   python src/detection/benchmark.py val 640      (also: val 1280, test 640, test 1280)
# Already-finished models are skipped, so you can stop and restart it, or rerun it after fine-tuning
# to add the fine-tuned models.
import glob
import os
import sys
import time

import pandas as pd
from ultralytics import YOLO

from frames import load_frames

MODELS = ["yolov8n.pt", "yolov8s.pt", "yolo11n.pt", "yolo11s.pt", "yolo26n.pt", "yolo26s.pt"]
MODELS += sorted(glob.glob("models/*_cepdof/weights/best.pt"))      # fine-tuned models, once they exist
LOW_CONF = 0.10                                                       # lowest threshold in the sweep


def run(weights, frames, imgsz):
    model = YOLO(weights)
    model.predict(frames["image_path"].iloc[0], imgsz=imgsz, verbose=False)       # warm-up, not timed
    rows, t0 = [], time.time()
    results = model.predict(list(frames["image_path"]), stream=True, imgsz=imgsz, conf=LOW_CONF,
                            classes=[0], max_det=300, verbose=False)
    for i, (r, f) in enumerate(zip(results, frames.itertuples())):
        confs = sorted(r.boxes.conf.tolist(), reverse=True)
        rows.append({"model": weights, "dataset": f.dataset, "sequence": f.sequence, "frame": f.frame,
                     "image_path": f.image_path, "gt": f.gt, "confs": ";".join(f"{c:.3f}" for c in confs),
                     "ms": r.speed["inference"]})                              # the model's own timer
        if i % 2000 == 0:
            print(f"  {weights}: {i}/{len(frames)} ({time.time() - t0:.0f} s)", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":                          # required on Windows
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 640
    out = f"results/raw_{split}_{imgsz}.csv"
    frames = load_frames(split)
    done = set(pd.read_csv(out, usecols=["model"])["model"]) if os.path.exists(out) else set()
    for m in MODELS:
        if m in done:
            print(f"already done, skipping: {m}")
            continue
        print(f"running {m} on {len(frames)} {split} frames at {imgsz} px")
        run(m, frames, imgsz).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
    print(f"Saved {out}")
