# src/detection/check_labels.py   (Step 9)
# Draws the Library Seats labels on a few images so you can see which class number means "person".
# Red = class 0, blue = class 1. Open results/label_checks/library_seats_*.jpg and set
# LIBRARY_SEATS_PERSON in make_gt.py to the class that sits on the people.
import glob
import os

import cv2
import numpy as np

os.makedirs("results/label_checks", exist_ok=True)
done = 0
for txt in sorted(glob.glob("data/raw/library_seats/*.txt")):
    if os.path.basename(txt).lower() in ("classes.txt", "_classes.txt"):
        continue
    img_path = os.path.splitext(txt)[0] + ".jpg"
    img = cv2.imread(img_path)
    if img is None:
        continue
    h, w = img.shape[:2]
    for line in open(txt):
        v = line.split()
        if len(v) < 9:
            continue
        pts = (np.array(v[1:9], dtype=float).reshape(4, 2) * [w, h]).astype(int)
        cv2.polylines(img, [pts], True, (0, 0, 255) if v[0] == "0" else (255, 0, 0), 2)
    out = f"results/label_checks/library_seats_{done + 1}.jpg"
    cv2.imwrite(out, img)
    print("Saved", out)
    done += 1
    if done == 5:
        break
if not done:
    print("No Library Seats images with labels found in data/raw/library_seats/")
