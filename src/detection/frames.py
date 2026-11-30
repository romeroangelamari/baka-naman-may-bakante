
import glob
import os
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage import PROCESSED, RAW  # noqa: E402


def folder_matches(folder, sequence):
    """True if every word+number of the sequence (segment1_cam2 -> segment 1, cam 2) appears in the folder path."""
    folder = folder.lower().replace("\\", "/")
    for word, num in re.findall(r"([a-z]+)(\d+)", sequence.lower()):
        if not re.search(rf"{word[:3]}[a-z_\- ]*0*{int(num)}(?!\d)", folder):
            return False
    return True


def load_frames(split):
    gt = pd.read_csv(PROCESSED / "gt_counts.csv")
    splits = pd.read_csv(PROCESSED / "splits.csv")
    frames = gt.merge(splits, on=["dataset", "sequence"])
    frames = frames[frames["split"] == split].copy()
    paths = {}                                             # (dataset, file name) -> every path with that name
    for ds in frames["dataset"].unique():
        folder = "airc_labeled" if ds == "airc" else ds
        base = RAW / folder
        for p in glob.glob(str(base / "**" / "*.*"), recursive=True):
            if p.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.setdefault((ds, os.path.basename(p)), []).append(p)

    def find(ds, seq, frame):
        cands = paths.get((ds, frame), [])
        if len(cands) <= 1:
            return cands[0] if cands else None
        base = str(RAW / ("airc_labeled" if ds == "airc" else ds))
        good = [p for p in cands if folder_matches(os.path.relpath(os.path.dirname(p), base), seq)]
        return good[0] if len(good) == 1 else None          # still ambiguous -> reported below

    frames["image_path"] = [find(d, s, f) for d, s, f in zip(frames["dataset"], frames["sequence"], frames["frame"])]
    missing = frames["image_path"].isna()
    print(f"{len(frames)} {split} frames, {missing.sum()} images not found")
    if missing.any():
        print(frames[missing].groupby("dataset").size().rename("not found").to_string())
    found = frames.dropna(subset=["image_path"])
    dup = found["image_path"].duplicated(keep=False)
    if dup.any():                                           # two labelled frames must never share one image
        ex = found[dup].sort_values("image_path").head(6)[["dataset", "sequence", "frame", "image_path"]]
        raise SystemExit("These labelled frames point to the same image file, so the folder names do not tell "
                         "the sequences apart. Send these lines to Claude:\n" + ex.to_string(index=False))
    return found.rename(columns={"gt_count": "gt"}).reset_index(drop=True)