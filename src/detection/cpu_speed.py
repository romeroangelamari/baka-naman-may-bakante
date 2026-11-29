# src/detection/cpu_speed.py   (Step 18)
# Times YOLO26n on the CPU (no GPU) at 640 and 1280 pixels, for the deployment feasibility (Table XX).
import pandas as pd
from ultralytics import YOLO

if __name__ == "__main__":
    imgs = pd.read_csv("results/benchmark_test_1280.csv")["image_path"].drop_duplicates()
    imgs = imgs.sample(min(100, len(imgs)), random_state=0)
    model = YOLO("yolo26n.pt")
    rows = []
    for imgsz in [640, 1280]:
        model.predict(imgs.iloc[0], imgsz=imgsz, device="cpu", verbose=False)            # warm-up
        ms = [model.predict(p, imgsz=imgsz, device="cpu", classes=[0], verbose=False)[0].speed["inference"]
              for p in imgs]
        rows.append({"model": "yolo26n", "device": "cpu", "imgsz": imgsz, "ms_median": pd.Series(ms).median(),
                     "ms_mean": sum(ms) / len(ms)})
        print(rows[-1])
    d = pd.DataFrame(rows)
    d["rooms_per_process_at_1_frame_per_min"] = (60_000 / d["ms_median"]).astype(int)
    d.to_csv("results/cpu_speed.csv", index=False)
    print(d.round(1).to_string(index=False))
