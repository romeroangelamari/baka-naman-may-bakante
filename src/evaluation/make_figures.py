"""Makes every Results and Discussion figure of the paper (Figs. 8 to 18) as 300-dpi PNG files.

Run from the project folder:
    python src/evaluation/make_figures.py
    python src/evaluation/make_figures.py results/load_test_cloud.csv results/load_test_laptop.csv

Inputs
  app/bakante.db                     occupancy, forecasts and campus calendar (Figs. 10, 11, 13)
  results/benchmark_test_1280.csv    per-frame test counts of each detector (Figs. 8, 9)
  load-test CSVs (optional args)     columns users, page_s, recommend_s, error (Fig. 18)
  results/*.csv from Steps 25-40      Figs. 12 and 14 to 17 (each figure is skipped until its step has run)
Output: results/figures/fig08_*.png ... fig18_*.png
"""
import sqlite3
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)
DB = Path("app/bakante.db")
BENCH = Path("results/benchmark_test_1280.csv")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight"})
BLUE, ORANGE, GREEN, RED, GREY, PURPLE = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#7f7f7f", "#9467bd"
ROOM = {"S1": "S1 Library", "S2": "S2 Large lecture", "S3": "S3 Small lecture",
        "S4": "S4 Lecture room", "S5": "S5 Study zone 1", "S6": "S6 Study zone 2"}
DATASET = {"cepdof": "CEPDOF", "frida": "FRIDA", "scut_head": "SCUT-HEAD", "rhc": "RHC",
           "library_seats": "Library Seats", "airc": "AIRC"}
MODEL = {"yolo26n.pt": "YOLO26n", "yolo26s.pt": "YOLO26s", "yolov8s.pt": "YOLOv8s"}


def model_name(m):
    m = str(m).replace("\\", "/")
    if "_cepdof/" in m:                                   # models/yolo26s_cepdof/weights/best.pt
        base = m.split("_cepdof/")[0].split("/")[-1]
        return "YOLO" + base[4:] + " fine-tuned"
    return MODEL.get(m, m.replace(".pt", ""))


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("saved", OUT / name)


# ======================= Fig. 8 and 9: detection =======================
def detection_figures():
    if not BENCH.exists():
        print(f"skip Figs. 8-9: {BENCH} not found")
        return
    b = pd.read_csv(BENCH)
    b["model"] = b["model"].map(model_name)
    b["abs_err"] = (b["pred"] - b["gt"]).abs()
    order = [m for m in ["YOLO26n", "YOLO26s", "YOLOv8s", "YOLO26s fine-tuned"] if m in set(b["model"])]

    # Fig. 8: count MAE per test dataset
    per = b.groupby(["dataset", "model"])["abs_err"].mean().unstack()[order]
    per.index = per.index.map(lambda d: DATASET.get(d, d))
    per = per.sort_values(order[0])
    fig, ax = plt.subplots(figsize=(7, 3.2))
    w = 0.8 / len(order)
    x = np.arange(len(per))
    for i, (m, c) in enumerate(zip(order, [BLUE, ORANGE, GREEN, PURPLE])):
        ax.bar(x + (i - (len(order) - 1) / 2) * w, per[m], w, label=m, color=c)
    ax.set_xticks(x, per.index)
    ax.set_ylabel("Count MAE (people per frame)")
    macro = per.mean()
    ax.set_title("Counting error on each test dataset at 1280 px (macro MAE: "
                 + ", ".join(f"{m} {macro[m]:.2f}" for m in order) + ")", fontsize=8.5)
    ax.set_ylim(0, per.values.max() * 1.25)
    ax.legend(ncol=len(order), loc="upper left", fontsize=7.5)
    save(fig, "fig08_detection_mae_by_dataset.png")

    # Fig. 9: detected vs true count for YOLO26n
    y = b[b["model"] == "YOLO26n"]
    fig, ax = plt.subplots(figsize=(4.2, 4))
    for d, g in y.groupby("dataset"):
        ax.scatter(g["gt"], g["pred"], s=4, alpha=0.35, label=DATASET.get(d, d))
    lim = max(y["gt"].max(), y["pred"].max()) * 1.05
    ax.plot([0, lim], [0, lim], color="black", lw=1, ls="--", label="Perfect count")
    ax.set_xlim(0, lim), ax.set_ylim(0, lim)
    ax.set_xlabel("True number of people in the frame")
    ax.set_ylabel("People detected by YOLO26n")
    ax.legend(markerscale=3, fontsize=7.5, loc="upper left")
    ax.set_title("YOLO26n counts versus true counts (test frames)")
    save(fig, "fig09_yolo26n_detected_vs_true.png")


# ======================= Fig. 10, 11 and 13: occupancy data =======================
def load_db():
    con = sqlite3.connect(DB)
    occ = pd.read_sql("SELECT * FROM occupancy", con, parse_dates=["ts"])
    cap = pd.read_sql("SELECT space_id, capacity FROM spaces", con).set_index("space_id")["capacity"]
    fc = pd.read_sql("SELECT space_id, ts, model, yhat, yhat_upper FROM forecasts WHERE model LIKE 'lgbm_det%'",
                     con, parse_dates=["ts"])
    cal = pd.read_sql("SELECT space_id, source_date, split FROM campus_calendar", con, parse_dates=["source_date"])
    con.close()
    occ["source_date"] = occ["ts"].dt.normalize()
    occ = occ.merge(cal, on=["space_id", "source_date"], how="left")
    return occ, cap, fc


def occupancy_figures():
    if not DB.exists():
        print(f"skip Figs. 10, 11, 13: {DB} not found")
        return
    occ, cap, fc = load_db()

    # Fig. 10: average hourly occupancy, 8 AM to 8 PM
    day = occ[(occ["ts"].dt.hour >= 8) & (occ["ts"].dt.hour < 20)].copy()
    day["share"] = day["count_true"] / day["space_id"].map(cap) * 100
    day["hour"] = day["ts"].dt.hour + day["ts"].dt.minute / 60
    prof = day.groupby(["space_id", "hour"])["share"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    styles = {"S1": (BLUE, "-"), "S2": (GREY, "--"), "S3": (GREEN, "--"),
              "S4": (ORANGE, "-"), "S5": (RED, "-"), "S6": (PURPLE, "-")}
    for sp in prof.columns:
        c, ls = styles.get(sp, (GREY, "-"))
        ax.plot(prof.index, prof[sp], color=c, ls=ls, lw=1.6, label=ROOM.get(sp, sp))
    ax.set_xticks(range(8, 21, 2), [f"{h % 12 or 12} {'AM' if h < 12 else 'PM'}" for h in range(8, 21, 2)])
    ax.set_ylabel("Average occupancy (% of capacity)")
    ax.set_title("Average occupancy by time of day (all days, true counts)")
    ax.legend(ncol=3, fontsize=7.5, loc="upper right")
    save(fig, "fig10_hourly_profiles.png")

    # Fig. 11: true and detector-like counts on one test day per space
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2), sharex=False)
    for ax, sp in zip(axes.flat, sorted(occ["space_id"].unique())):
        g = occ[(occ["space_id"] == sp) & (occ["split"] == "test")]
        if g.empty:
            ax.set_visible(False)
            continue
        busiest = g.groupby("source_date")["count_true"].max().idxmax()
        d = g[(g["source_date"] == busiest) & (g["ts"].dt.hour >= 7) & (g["ts"].dt.hour < 21)]
        ax.plot(d["ts"].dt.hour + d["ts"].dt.minute / 60, d["count_true"], color="black", lw=1.4, label="True")
        ax.plot(d["ts"].dt.hour + d["ts"].dt.minute / 60, d["count_detector"], color=ORANGE, lw=1.2,
                label="Detector-like")
        ax.axhline(cap[sp], color=RED, lw=0.8, ls=":")
        ax.set_title(ROOM.get(sp, sp), fontsize=8.5)
        ax.set_xticks([8, 12, 16, 20], ["8", "12", "4", "8"])
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.supxlabel("Hour of day (busiest test day of each space; dotted line = capacity)", fontsize=8.5)
    fig.supylabel("People", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig11_true_vs_detector_counts.png")

    # Fig. 13: one test day of S1, 60-minute LightGBM forecast with cautious range, vs persistence
    sp = "S1"
    g = occ[(occ["space_id"] == sp) & (occ["split"] == "test")].sort_values("ts")
    if g.empty:
        return
    busiest = g.groupby("source_date")["count_true"].max().idxmax()
    d = g[g["source_date"] == busiest].set_index("ts")
    f = fc[(fc["space_id"] == sp) & (fc["model"] == "lgbm_det_60min")].set_index("ts")
    d = d.join(f[["yhat", "yhat_upper"]], how="left")
    last = g.set_index("ts")["count_detector"]
    d["persistence"] = last.reindex(d.index - pd.Timedelta(minutes=60)).values    # the count 60 min earlier
    d = d[(d.index.hour >= 8) & (d.index.hour < 20)]
    h = d.index.hour + d.index.minute / 60
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.fill_between(h, d["yhat"], d["yhat_upper"], color=BLUE, alpha=0.15, label="Cautious range (q = 0.9)")
    ax.plot(h, d["count_true"], color="black", lw=1.6, label="True count")
    ax.plot(h, d["yhat"], color=BLUE, lw=1.4, label="LightGBM, 60 min ahead")
    ax.plot(h, d["persistence"], color=ORANGE, lw=1.1, ls="--", label="Persistence, 60 min ahead")
    ax.set_xticks(range(8, 21, 2), [f"{x % 12 or 12} {'AM' if x < 12 else 'PM'}" for x in range(8, 21, 2)])
    ax.set_ylabel("People")
    ax.set_title(f"Forecasts from detector-like counts, {ROOM[sp]}, test day {busiest:%b %d, %Y}")
    ax.legend(ncol=2, fontsize=7.5, loc="upper left")
    save(fig, "fig13_forecast_example_S1.png")


# ======================= Figs. 12, 14 to 17: from the result files =======================
R = Path("results")


def need(*names):
    missing = [n for n in names if not (R / n).exists()]
    if missing:
        print("skip: run the step that makes " + ", ".join(f"results/{m}" for m in missing))
    return not missing


def result_figures():
    # Fig. 12: real vs simulated camera error on CO2FISHEYE (Step 25, validate_injection.py)
    if need("injection_validation_levels.csv"):
        t = pd.read_csv(R / "injection_validation_levels.csv")
        t["level"] = t["level"].replace({"0-5": "0–5", "6-15": "6–15", "16+": "16 or more"})
        fig, ax = plt.subplots(figsize=(4.6, 3))
        x = np.arange(len(t))
        ax.bar(x - 0.2, t["real_MAE"], 0.4, label="Real fisheye camera", color=GREEN)
        ax.bar(x + 0.2, t["simulated_MAE"], 0.4, label="Simulated (YOLO26n errors)", color=ORANGE)
        top = max(t["real_MAE"].max(), t["simulated_MAE"].max())
        for i, (r, sm) in enumerate(zip(t["real_MAE"], t["simulated_MAE"])):
            ax.text(i - 0.2, r + top * 0.015, f"{r:.2f}", ha="center", fontsize=7)
            ax.text(i + 0.2, sm + top * 0.015, f"{sm:.2f}", ha="center", fontsize=7)
        ax.set_xticks(x, t["level"])
        ax.set_xlabel("People in the room")
        ax.set_ylabel("MAE (people per 15-min interval)")
        ax.set_title("CO2FISHEYE: real versus simulated camera error")
        ax.legend()
        save(fig, "fig12_simulated_vs_real_error.png")

    # Fig. 14: forecast MAE, persistence vs LightGBM, detector-like inputs (Step 30, lgbm_model.py detector)
    if need("forecast_comparison_detector.csv"):
        t = pd.read_csv(R / "forecast_comparison_detector.csv").rename(columns={"Unnamed: 0": "space_id"})
        t = t.rename(columns={t.columns[0]: "space_id"})
        t = t[t["space_id"] != "S2"].reset_index(drop=True)           # S2's test week was empty
        fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=True)
        for ax, h in zip(axes, ["15min", "60min"]):
            x = np.arange(len(t))
            p_, l_ = t[f"persistence {h}"], t[f"lightgbm {h}"]
            ax.bar(x - 0.2, p_, 0.4, label="Persistence", color=GREY)
            ax.bar(x + 0.2, l_, 0.4, label="LightGBM", color=BLUE)
            for i, (p, l) in enumerate(zip(p_, l_)):
                change = (l - p) / p * 100
                ax.text(i + 0.2, l + 0.1, f"{change:+.0f}%", ha="center", fontsize=7,
                        color=GREEN if change < 0 else RED)
            ax.set_xticks(x, t["space_id"])
            ax.set_title(f"{h[:-3]} minutes ahead")
        axes[0].set_ylabel("Forecast MAE (people)")
        axes[0].legend(loc="upper left")
        fig.suptitle("Forecast error on test days using detector-like inputs (labels: change vs persistence)",
                     fontsize=9)
        fig.tight_layout()
        save(fig, "fig14_forecast_mae_detector_inputs.png")

    # Fig. 15: RSR by policy with 95% CI, and by lead time (Step 37, rsr.py)
    if need("rsr_summary.csv", "rsr_requests.csv"):
        t = pd.read_csv(R / "rsr_summary.csv")
        t = t[t["tie"] == 0.05].set_index("policy").reindex(["point", "system", "true", "random", "static"]).dropna(how="all")
        labels = {"point": "Point\nforecast", "system": "Cautious\nforecast\n(system)",
                  "true": "Perfect\ncounts,\ncautious", "random": "Random\neligible\nroom",
                  "static": "Static\nleast-used\nroom"}
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3), gridspec_kw={"width_ratios": [1.6, 1]})
        err = np.vstack([t["RSR_%"] - t["CI95_low_%"], t["CI95_high_%"] - t["RSR_%"]])
        colors = [ORANGE if p == "system" else (BLUE if p in ["point", "true"] else GREY) for p in t.index]
        a1.bar(range(len(t)), t["RSR_%"], yerr=err, capsize=3, color=colors, alpha=0.9)
        for i, (v, hi) in enumerate(zip(t["RSR_%"], t["CI95_high_%"])):
            a1.text(i, hi + 1.5, f"{v:.1f}%", ha="center", fontsize=7)
        a1.set_xticks(range(len(t)), [labels[p] for p in t.index], fontsize=7)
        a1.set_ylim(0, 105)
        a1.set_ylabel("Top-1 RSR (%)")
        a1.set_title(f"By policy ({int(t['requests'].iloc[0])} requests, 95% CI)")
        r = pd.read_csv(R / "rsr_requests.csv")
        r = r[(r["policy"] == "system") & (r["tie"] == 0.05)]
        lead = r.groupby("lead")["correct"].agg(["mean", "size"])
        rate = lead["mean"] * 100
        se = 1.96 * np.sqrt(lead["mean"] * (1 - lead["mean"]) / lead["size"]) * 100
        a2.errorbar(lead.index, rate, yerr=se, marker="o", color=ORANGE, capsize=3)
        a2.set_xticks(lead.index)
        a2.set_ylim(0, 105)
        a2.set_xlabel("Minutes between request and start")
        a2.set_title("System, by lead time (95% CI)")
        fig.tight_layout()
        save(fig, "fig15_rsr.png")

    # Fig. 16: crowding simulation (Step 38, simulate.py)
    if need("simulation_summary.csv"):
        t = pd.read_csv(R / "simulation_summary.csv")
        g, sft = (t[t["policy"] == p].set_index("students") for p in ["greedy_cautious", "soft_cautious"])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 3))
        a1.plot(g.index, g["overflow_%"], marker="o", color=RED, label="Greedy (no reservations)")
        a1.plot(sft.index, sft["overflow_%"], marker="o", color=BLUE, label="Soft reservations")
        a1.set_xlabel("Students requesting the same hour")
        a1.set_ylabel("Students sent to a full room (%)")
        a1.set_xticks(g.index)
        a1.legend()
        a2.plot(g.index, g["gini"], marker="o", color=RED, label="Greedy")
        a2.plot(sft.index, sft["gini"], marker="o", color=BLUE, label="Soft reservations")
        a2.set_xlabel("Students requesting the same hour")
        a2.set_ylabel("Gini coefficient of room loads")
        a2.set_xticks(g.index)
        a2.set_ylim(0, max(0.7, g["gini"].max() * 1.15))
        for x in sft.index:
            a2.annotate(f"{sft.loc[x, 'rooms_used']:.1f} rooms", (x, sft.loc[x, "gini"]), textcoords="offset points",
                        xytext=(0, -12), ha="center", fontsize=6.5, color=BLUE)
        a2.legend()
        fig.suptitle("Crowding simulation with the cautious forecast", fontsize=9)
        fig.tight_layout()
        save(fig, "fig16_crowding_simulation.png")

    # Fig. 17: required counting accuracy (Step 41, from end_to_end.py)
    if need("end_to_end.csv"):
        t = pd.read_csv(R / "end_to_end.csv").sort_values("count_MAE").reset_index(drop=True)
        fig, a1 = plt.subplots(figsize=(7, 3.4))
        a1.plot(t["count_MAE"], t["agree_top1_%"], marker="o", color=BLUE, label="Top-1 agreement with perfect counts")
        a1.set_xlabel("Counting MAE of the scenario (people per 15-min interval)")
        a1.set_ylabel("Top-1 agreement (%)", color=BLUE)
        a1.set_ylim(min(40, t["agree_top1_%"].min() - 5), 105)
        a2 = a1.twinx()
        a2.plot(t["count_MAE"], t["overflow_50_%"], marker="s", color=RED, label="Overflow at 50 students")
        a2.set_ylabel("Overflow at 50 students (%)", color=RED)
        a2.set_ylim(0, max(2, t["overflow_50_%"].max() * 1.3))
        a2.spines["right"].set_visible(True)
        a2.grid(False)
        for i, r in t.iterrows():
            a1.annotate(r["scenario"].replace(" (selected)", "").replace(" (CO2FISHEYE)", ""),
                        (r["count_MAE"], r["agree_top1_%"]), textcoords="offset points",
                        xytext=(5, 6 if i % 2 == 0 else -11), fontsize=6.5)
        if "p_50" in t:                                   # shade where overflow is significantly worse
            worse = t[(t["p_50"] < 0.05) & (t["overflow_50_%"] > t.loc[0, "overflow_50_%"] + 0.5)]
            if len(worse):
                a1.axvspan(worse["count_MAE"].min() - 0.1, t["count_MAE"].max() + 0.2, color=RED, alpha=0.06)
        lines = a1.get_lines()[:1] + a2.get_lines()[:1]
        a1.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.5)
        a1.set_xlim(-0.2, t["count_MAE"].max() + 0.6)
        a1.set_title("How accurate must counting be? (end-to-end scenarios)", pad=10)
        save(fig, "fig17_required_counting_accuracy.png")


# ======================= Fig. 18: load test =======================
def load_test_figure(paths):
    runs = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            print(f"skip {p}: not found")
            continue
        d = pd.read_csv(p)
        d["setup"] = {"cloud": "Streamlit Community Cloud", "laptop": "Laptop (local)"}.get(
            next((k for k in ["cloud", "laptop"] if k in p.stem), ""), p.stem)
        runs.append(d)
    if not runs:
        print("skip Fig. 18: give the load-test CSV files as arguments")
        return
    d = pd.concat(runs)
    d["ok"] = d["error"].fillna("").astype(str).eq("")
    s = d.groupby(["setup", "users"]).agg(success=("ok", "mean"), page=("page_s", "median"),
                                          rec=("recommend_s", "median")).reset_index()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 3))
    for (setup, g), c in zip(s.groupby("setup"), [BLUE, ORANGE, GREEN]):
        a1.plot(g["users"], g["success"] * 100, marker="o", color=c, label=setup)
        a2.plot(g["users"], g["page"], marker="o", color=c, label=f"{setup}: page")
        a2.plot(g["users"], g["rec"], marker="s", ls="--", color=c, label=f"{setup}: recommendation")
    a1.set_ylim(0, 105)
    a1.set_xlabel("Simultaneous users"), a1.set_ylabel("Sessions completed (%)")
    a2.set_xlabel("Simultaneous users"), a2.set_ylabel("Median time (s)")
    a1.legend(fontsize=7)
    a2.legend(fontsize=6.5)
    fig.suptitle("Load test of the deployed dashboard", fontsize=9)
    fig.tight_layout()
    save(fig, "fig18_load_test.png")


if __name__ == "__main__":
    detection_figures()
    occupancy_figures()
    result_figures()
    load_test_figure(sys.argv[1:])
