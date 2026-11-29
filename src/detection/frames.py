# src/detection/frames.py
# Finds the labelled frames of a split (val or test) and the image file of each one on disk.
import glob
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage import PROCESSED, RAW  # noqa: E402


def load_frames(split):
    gt = pd.read_csv(PROCESSED / "gt_counts.csv")
    splits = pd.read_csv(PROCESSED / "splits.csv")
    frames = gt.merge(splits, on=["dataset", "sequence"])
    frames = frames[frames["split"] == split].copy()
    paths = {}
    for ds in frames["dataset"].unique():
        folder = "airc_labeled" if ds == "airc" else ds
        for p in glob.glob(str(RAW / folder / "**" / "*.*"), recursive=True):
            if p.lower().endswith((".jpg", ".jpeg", ".png")):
                paths[(ds, os.path.basename(p))] = p
    frames["image_path"] = [paths.get((d, f)) for d, f in zip(frames["dataset"], frames["frame"])]
    missing = frames["image_path"].isna()
    print(f"{len(frames)} {split} frames, {missing.sum()} images not found")
    if missing.any():
        print(frames[missing].groupby("dataset").size().rename("not found").to_string())
    return frames.dropna(subset=["image_path"]).rename(columns={"gt_count": "gt"}).reset_index(drop=True)
