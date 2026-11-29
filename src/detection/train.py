# src/detection/train.py   (Step 16)
# Fine-tunes a small model on the CEPDOF training videos, with the settings reported in the paper:
# up to 50 epochs, early stopping after 10 epochs without improvement, 50% of the training frames.
# Run on Google Colab (T4 GPU) or a laptop GPU:   python src/detection/train.py yolo26s.pt
import sys

from ultralytics import YOLO

if __name__ == "__main__":           # required on Windows
    weights = sys.argv[1] if len(sys.argv) > 1 else "yolo26s.pt"
    batch = int(sys.argv[2]) if len(sys.argv) > 2 else 16      # 16 on a Colab T4; use 8 on a 4 GB laptop GPU
    name = weights.replace(".pt", "") + "_cepdof"
    YOLO(weights).train(
        data="data/yolo_cepdof/cepdof.yaml",
        epochs=50,
        patience=10,          # stop when validation mAP has not improved for 10 epochs
        fraction=0.5,         # train on half of the training frames (neighbouring frames are near-duplicates)
        imgsz=640,
        batch=batch,
        workers=2,
        seed=42,
        project="models",
        name=name,
        exist_ok=True,
    )
