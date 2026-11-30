import glob
import os
import shutil

import cv2

SRC = "data/yolo_cepdof"
DST = "data/colab/yolo_cepdof"
LONG_SIDE = 640

for split in ["train", "val"]:
    os.makedirs(f"{DST}/images/{split}", exist_ok=True)
    shutil.copytree(f"{SRC}/labels/{split}", f"{DST}/labels/{split}", dirs_exist_ok=True)
    paths = sorted(glob.glob(f"{SRC}/images/{split}/*.*"))
    for i, p in enumerate(paths):
        out = f"{DST}/images/{split}/{os.path.basename(p)}"
        if os.path.exists(out):
            continue                                    # already done (safe to rerun)
        img = cv2.imread(p)
        if img is None:
            print("could not read", p)
            continue
        h, w = img.shape[:2]
        scale = LONG_SIDE / max(h, w)
        if scale < 1:
            img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if i % 2000 == 0:
            print(f"{split}: {i}/{len(paths)}", flush=True)
    print(f"{split}: {len(paths)} images")

with open(f"{DST}/cepdof.yaml", "w") as f:
    f.write("path: /content/project/data/yolo_cepdof\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")

size = sum(os.path.getsize(p) for p in glob.glob(f"{DST}/**/*.*", recursive=True)) / 1e9
print(f"Done: {DST} is {size:.2f} GB. Zip that folder (it must be named yolo_cepdof) and upload the zip.")