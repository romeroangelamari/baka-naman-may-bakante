# src/detection/benchmark_fast.py   (Step 17, faster alternative to "benchmark.py test 640/1280")
# Opens each test image ONCE and runs every model at both input sizes on it, instead of opening the
# same large image 16 times. Same predictions and same output files as benchmark.py:
#   results/raw_test_640.csv and results/raw_test_1280.csv
#   python src/detection/benchmark_fast.py                 (default split: test)
#   python src/detection/benchmark_fast.py test --redo frida
#       removes that dataset's rows first (a backup .bak copy is kept) and runs them again
# It only runs the (model, size, frame) combinations missing from the files, so it is safe to stop
# (Ctrl+C) and restart: progress is saved every 500 images in results/raw_<split>_progress_*.csv.
# Saved rows whose image path no longer matches the labelled frame are removed and run again.
import os
import shutil
import sys
import time

import cv2
import pandas as pd
from ultralytics import YOLO

from benchmark import LOW_CONF, MODELS
from frames import load_frames

SIZES = [640, 1280]
SAVE_EVERY = 500
KEY = ["model", "dataset", "sequence", "frame"]


def existing_keys(*paths):
    keys = set()
    for p in paths:
        if os.path.exists(p):
            d = pd.read_csv(p, usecols=KEY, dtype=str, keep_default_na=False)
            keys |= set(map(tuple, d[KEY].values))
    return keys


if __name__ == "__main__":                          # required on Windows
    args = sys.argv[1:]
    redo = args[args.index("--redo") + 1] if "--redo" in args else None
    split = args[0] if args and not args[0].startswith("--") else "test"
    frames = load_frames(split)
    out = {s: f"results/raw_{split}_{s}.csv" for s in SIZES}
    prog = {s: f"results/raw_{split}_progress_{s}.csv" for s in SIZES}

    if redo:
        for s in SIZES:
            for p in [out[s], prog[s]]:
                if os.path.exists(p):
                    if p == out[s]:
                        shutil.copy(p, p + ".bak")
                    d = pd.read_csv(p, keep_default_na=False)
                    d[d["dataset"] != redo].to_csv(p, index=False)
                    print(f"removed {int((d['dataset'] == redo).sum())} {redo} rows from {p}")

    # drop saved rows whose image no longer matches its labelled frame (e.g. after the FRIDA folder fix),
    # so exactly those are run again; a backup .bak copy is kept
    right = {(d, q, str(f)): p for d, q, f, p in zip(frames["dataset"], frames["sequence"], frames["frame"],
                                                     frames["image_path"])}
    for s in SIZES:
        for p in [out[s], prog[s]]:
            if not os.path.exists(p):
                continue
            d = pd.read_csv(p, keep_default_na=False)
            ok = [right.get((a, b, str(c))) == e for a, b, c, e in zip(d["dataset"], d["sequence"], d["frame"],
                                                                         d["image_path"])]
            bad = len(d) - sum(ok)
            if bad:
                if p == out[s] and not os.path.exists(p + ".bak"):
                    shutil.copy(p, p + ".bak")
                d[ok].to_csv(p, index=False)
                print(f"{p}: {bad} rows pointed to the wrong image and will be run again "
                      f"({d.loc[[not x for x in ok], 'dataset'].value_counts().to_dict()})")

    have = {s: existing_keys(out[s], prog[s]) for s in SIZES}
    work = []                                        # (frame row, [(model, size), ...]) still to run
    for f in frames.itertuples():
        jobs = [(m, s) for s in SIZES for m in MODELS
                if (m, f.dataset, f.sequence, str(f.frame)) not in have[s]]
        if jobs:
            work.append((f, jobs))
    if not work:
        print("Nothing to do: every model is finished at both sizes for every frame.")
    else:
        print(f"{len(frames) - len(work)} images complete, {len(work)} images to run "
              f"({sum(len(j) for _, j in work)} model-size runs)")
        models = {m: YOLO(m) for m in {m for _, jobs in work for m, _ in jobs}}
        first = cv2.imread(work[0][0].image_path)
        for m in models:                             # warm-up, not timed
            for s in SIZES:
                models[m].predict(first, imgsz=s, verbose=False)

        rows = {s: [] for s in SIZES}

        def flush():
            for s in SIZES:
                if rows[s]:
                    pd.DataFrame(rows[s]).to_csv(prog[s], mode="a", header=not os.path.exists(prog[s]), index=False)
                    rows[s] = []

        t0 = time.time()
        for i, (f, jobs) in enumerate(work, 1):
            img = cv2.imread(f.image_path)           # opened once for all models and sizes
            if img is None:
                print("could not read", f.image_path)
                continue
            for m, s in jobs:
                r = models[m].predict(img, imgsz=s, conf=LOW_CONF, classes=[0], max_det=300, verbose=False)[0]
                confs = sorted(r.boxes.conf.tolist(), reverse=True)
                rows[s].append({"model": m, "dataset": f.dataset, "sequence": f.sequence, "frame": f.frame,
                                "image_path": f.image_path, "gt": f.gt,
                                "confs": ";".join(f"{c:.3f}" for c in confs), "ms": r.speed["inference"]})
            if i % SAVE_EVERY == 0:
                flush()
                rate = (time.time() - t0) / i
                print(f"  {i}/{len(work)} images, {rate:.2f} s per image, "
                      f"about {rate * (len(work) - i) / 3600:.1f} h left", flush=True)
        flush()

    # merge the progress rows into the result files, sorted by model
    order = {m: k for k, m in enumerate(MODELS)}
    for s in SIZES:
        if not os.path.exists(prog[s]):
            continue
        parts = [pd.read_csv(p, keep_default_na=False) for p in [out[s], prog[s]] if os.path.exists(p)]
        d = pd.concat(parts, ignore_index=True).drop_duplicates(subset=KEY, keep="last")
        d = d.sort_values("model", key=lambda c: c.map(order), kind="stable")
        d.to_csv(out[s], index=False)
        os.remove(prog[s])
        print(f"Saved {out[s]}: {d['model'].nunique()} models, {len(d)} rows")