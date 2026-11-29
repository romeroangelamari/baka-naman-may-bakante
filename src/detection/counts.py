# src/detection/counts.py
# Turns the saved box confidences into people counts for any threshold.
import numpy as np
import pandas as pd

THRESHOLDS = np.round(np.arange(0.10, 0.601, 0.05), 2)


def load_raw(path):
    raw = pd.read_csv(path, keep_default_na=False)
    raw["conf_list"] = [np.array([float(x) for x in s.split(";")]) if s else np.array([]) for s in raw["confs"]]
    return raw


def count_at(raw, threshold):
    """Number of person boxes with confidence >= threshold, for every frame."""
    return np.array([(c >= threshold - 1e-9).sum() for c in raw["conf_list"]])
