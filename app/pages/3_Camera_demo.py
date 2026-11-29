"""Camera demo: count people with the selected detector (YOLO26n) in any photo, video or camera picture,
and replay a recorded CEPDOF sequence. This shows the first step of the system: video to people counts."""
import json
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Camera demo · Baka Naman May Bakante", page_icon="🎥", layout="wide")
import db  # noqa: E402

# ---------- detector settings (the model selected in the study) ----------
MODEL_FILE = db.APP_DIR / "yolo26n.pt"                 # committed to the repo; downloaded if missing
SETTINGS = db.APP_DIR / "demo" / "detector.json"        # written by src/detection/replay_demo.py (Step 26)
_det = json.loads(SETTINGS.read_text()) if SETTINGS.exists() else {}
CONF = float(_det.get("conf", 0.25))                    # the YOLO26n threshold validated in Step 14
IMG_SIZE = int(_det.get("imgsz", 1280))                 # input size selected in the study
MAX_FRAMES = 240     # limit per video so a long upload does not overload the free server


@st.cache_resource(show_spinner="Loading YOLO26n...")
def load_model():
    from ultralytics import YOLO          # imported here so the other pages load fast
    return YOLO(str(MODEL_FILE) if MODEL_FILE.exists() else "yolo26n.pt")


def count_people(model, frame_bgr, imgsz, conf):
    """Run YOLO26n on one image (BGR array). Returns the number of people and the image with boxes (RGB)."""
    r = model.predict(frame_bgr, imgsz=imgsz, conf=conf, classes=[0], max_det=300, verbose=False)[0]
    boxed = np.ascontiguousarray(r.plot(labels=False, conf=False, line_width=2)[:, :, ::-1])
    return len(r.boxes), boxed


def settings(key):
    c1, c2 = st.columns(2)
    imgsz = c1.select_slider("Input size (pixels)", [640, 960, 1280], value=IMG_SIZE, key=f"sz_{key}",
                             help="1280 px was selected in the study. 640 px is about four times faster on a CPU.")
    conf = c2.slider("Confidence threshold", 0.05, 0.90, CONF, 0.05, key=f"cf_{key}",
                     help="Detections below this confidence are ignored.")
    return imgsz, conf


def sampled_frames(cap, step, total, limit):
    """Yield (frame number, frame) for every step-th frame, at most `limit` of them.
    Jumping straight to each sampled frame is fastest; videos that do not report their
    length are read from start to end instead."""
    if total > 0:
        for idx in list(range(0, total, step))[:limit]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                return
            yield idx, frame
    else:
        idx = n = 0
        while n < limit and cap.grab():
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    return
                yield idx, frame
                n += 1
            idx += 1


st.title("From camera to count")
st.write("The selected detector, **YOLO26n**, counts the people in a picture. Use your own photo or video, "
         "take a picture with your camera, or replay a recorded overhead-camera sequence. Uploaded files are "
         "processed in memory for this session only and are not saved.")

tab_photo, tab_video, tab_cam, tab_replay = st.tabs(
    ["📷 Photo", "🎞️ Video", "🤳 Camera", "▶️ Recorded CEPDOF replay"])

# ---------- 1. Photos ----------
with tab_photo:
    files = st.file_uploader("Upload one or more photos", type=["jpg", "jpeg", "png", "bmp", "webp"],
                             accept_multiple_files=True)
    imgsz, conf = settings("photo")
    if files:
        model = load_model()
        for f in files:
            img = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                st.error(f"{f.name}: this file could not be read as an image.")
                continue
            t0 = time.perf_counter()
            n, boxed = count_people(model, img, imgsz, conf)
            secs = time.perf_counter() - t0
            left, right = st.columns([3, 1])
            left.image(boxed, caption=f"{f.name}: detected people are boxed")
            right.metric("People counted", n)
            right.caption(f"Processed in {secs:.2f} s on this server's CPU at {imgsz} px.")

# ---------- 2. Videos ----------
with tab_video:
    vid = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv", "webm"])
    imgsz_v, conf_v = settings("video")
    every = st.slider("Count one frame every … seconds", 1, 30, 5,
                      help="The study counts one frame per room per minute; a shorter step gives a smoother curve.")
    if vid is not None and st.button("Count people in this video", type="primary"):
        model = load_model()
        with tempfile.NamedTemporaryFile(suffix=Path(vid.name).suffix, delete=False) as tmp:
            tmp.write(vid.getvalue())
            path = tmp.name
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)      # some files do not report it (0)
        step = max(1, int(round(fps * every)))
        n_wanted = min(MAX_FRAMES, -(-total // step)) if total > 0 else MAX_FRAMES
        if not cap.isOpened():
            st.error("This video could not be read. Try an MP4 file.")
        else:
            if total // step > MAX_FRAMES:
                st.warning(f"Only the first {MAX_FRAMES} sampled frames ({MAX_FRAMES * every / 60:.0f} minutes) "
                           "are counted, to keep the free server responsive.")
            bar, rows, frames = st.progress(0.0, text="Counting..."), [], {}
            keep_every = max(1, n_wanted // 40)
            t0 = time.perf_counter()
            for idx, frame in sampled_frames(cap, step, total, n_wanted):
                n, boxed = count_people(model, frame, imgsz_v, conf_v)
                if len(rows) % keep_every == 0:              # keep about 40 small frames to look at, not all
                    h, w = boxed.shape[:2]
                    frames[idx / fps] = cv2.resize(boxed, (640, int(h * 640 / w))) if w > 640 else boxed
                rows.append({"time_s": idx / fps, "people": n})
                bar.progress(len(rows) / n_wanted, text=f"Counted {len(rows)} of {n_wanted} frames")
            secs = time.perf_counter() - t0
            if rows:
                st.session_state["video_result"] = (vid.name, pd.DataFrame(rows), frames, secs, imgsz_v)
            else:
                st.error("No frames could be read from this video. Try an MP4 file.")
        cap.release()
        os.unlink(path)
    if "video_result" in st.session_state:
        name, d, frames, secs, used_sz = st.session_state["video_result"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Frames counted", len(d))
        c2.metric("Median people", f"{d['people'].median():.0f}")
        c3.metric("Most people", int(d["people"].max()))
        c4.metric("Time per frame", f"{secs / max(len(d), 1):.2f} s")
        d["minute"] = (d["time_s"] // 60).astype(int)
        per_min = d.groupby("minute")["people"].median()
        g = go.Figure()
        g.add_trace(go.Scatter(x=d["time_s"] / 60, y=d["people"], mode="lines+markers", name="Count per frame",
                               line=dict(color="#90caf9")))
        g.add_trace(go.Scatter(x=per_min.index + 0.5, y=per_min.values, mode="lines+markers",
                               name="Median per minute (used by the system)", line=dict(color="#1976d2", width=3)))
        g.update_layout(height=320, xaxis_title="Minutes into the video", yaxis_title="People",
                        margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(g)
        t = st.select_slider("Look at a frame", options=list(frames.keys()),
                             format_func=lambda s: f"{int(s // 60)}:{int(s % 60):02d}")
        st.image(frames[t], caption=f"{name} at {int(t // 60)}:{int(t % 60):02d}: "
                                    f"{int(d.loc[d['time_s'] == t, 'people'].iloc[0])} people detected")
        st.download_button("Download the counts (CSV)", d[["time_s", "people"]].to_csv(index=False),
                           file_name=f"{Path(name).stem}_counts.csv", mime="text/csv")

# ---------- 3. Camera picture ----------
with tab_cam:
    st.write("Take a picture with your device's camera. Nothing is stored.")
    shot = st.camera_input("Camera")
    imgsz_c, conf_c = settings("cam")
    if shot is not None:
        model = load_model()
        img = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        n, boxed = count_people(model, img, imgsz_c, conf_c)
        left, right = st.columns([3, 1])
        left.image(boxed, caption="Detected people are boxed")
        right.metric("People counted", n)

# ---------- 4. Recorded CEPDOF replay ----------
with tab_replay:
    st.write("A recorded overhead-camera sequence from CEPDOF, counted beforehand with YOLO26n at 1280 px and "
             "compared with its human-labelled counts. Frame times are spaced 10 seconds apart for the replay.")
    demo = db.APP_DIR / "demo"
    if not (demo / "demo_counts.csv").exists():
        st.warning("Replay files not found. Run `python src/detection/replay_demo.py` (it writes app/demo).")
    else:
        d = pd.read_csv(demo / "demo_counts.csv", parse_dates=["ts"])
        m = pd.read_csv(demo / "demo_per_minute.csv", parse_dates=["ts"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Frames processed", len(d))
        c2.metric("Counting error per frame (MAE)", f"{(d['pred'] - d['gt']).abs().mean():.2f} people")
        c3.metric("Counting error per minute (MAE)", f"{(m['pred'] - m['gt']).abs().mean():.2f} people")
        g = go.Figure()
        g.add_trace(go.Scatter(x=m["ts"], y=m["gt"], name="True count", line=dict(color="#424242")))
        g.add_trace(go.Scatter(x=m["ts"], y=m["pred"], name="Detected (YOLO26n)", line=dict(color="#1976d2")))
        g.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="People",
                        xaxis=dict(tickformat="%H:%M"), legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(g)
        st.caption("Per-minute medians, the same smoothing the system uses before forecasting.")
        saved = d[d["saved_frame"].fillna("").astype(str).str.len() > 0]
        if len(saved):
            i = st.select_slider("Frame", options=saved.index.tolist(),
                                 format_func=lambda k: f"{d.loc[k, 'ts']:%H:%M:%S}")
            row = d.loc[i]
            rel = str(row["saved_frame"]).replace("\\", "/").split("demo/")[-1]
            img_path = demo / rel
            left, right = st.columns([3, 1])
            if img_path.exists():
                left.image(str(img_path), caption="Detected people are boxed")
            right.metric("True count", int(row["gt"]))
            right.metric("Detected", int(row["pred"]), delta=int(row["pred"] - row["gt"]), delta_color="off")

# ---------- Data source ----------
st.divider()
st.markdown("#### Data source and model")
st.caption(
    "Replay frames and true counts: **CEPDOF** (Challenging Events for Person Detection from Overhead Fisheye "
    "images), Visual Information Processing Lab, Boston University. "
    "[Dataset page](https://vip.bu.edu/projects/vsns/cossy/datasets/cepdof/)  \n"
    "Z. Duan, M. O. Tezcan, H. Nakamura, P. Ishwar, and J. Konrad, “RAPiD: Rotation-aware people detection in "
    "overhead fisheye images,” in *Proc. IEEE/CVF CVPR Workshops*, 2020, "
    "doi: [10.1109/CVPRW50498.2020.00326](https://doi.org/10.1109/CVPRW50498.2020.00326).  \n"
    "Detector: YOLO26n (Ultralytics), pretrained on COCO, person class only."
)
