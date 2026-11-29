"""Runs the build steps in the right order and stops at the first error.

    python run_pipeline.py 3 4 5 6 7      run Phases 3 to 7 (after the detection results exist)
    python run_pipeline.py 2b             re-score detection after fine-tuning (needs the GPU)
    python run_pipeline.py --list         show every step without running it

Each step's output is saved in results/logs/, so you can read it later or paste it into the paper.
Fine-tuning (Step 16) runs on Google Colab and the load test needs the app running, so they are not here.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHASES = {
    "1": [("make_gt", "src/detection/make_gt.py"),
          ("make_splits", "src/detection/make_splits.py"),
          ("check_labels", "src/detection/check_labels.py")],
    "2": [("benchmark_val_640", "src/detection/benchmark.py val 640"),
          ("benchmark_val_1280", "src/detection/benchmark.py val 1280"),
          ("sweep", "src/detection/sweep.py"),
          ("make_yolo_cepdof", "src/detection/make_yolo_cepdof.py"),
          ("check_yolo_labels", "src/detection/check_yolo_labels.py")],
    "2b": [("benchmark_val_640", "src/detection/benchmark.py val 640"),       # adds the fine-tuned models
           ("benchmark_val_1280", "src/detection/benchmark.py val 1280"),
           ("sweep", "src/detection/sweep.py"),
           ("benchmark_test_640", "src/detection/benchmark.py test 640"),
           ("benchmark_test_1280", "src/detection/benchmark.py test 1280"),
           ("evaluate", "src/detection/evaluate.py"),
           ("cpu_speed", "src/detection/cpu_speed.py"),
           ("tensorrt_bench", "src/detection/tensorrt_bench.py"),
           ("replay_demo", "src/detection/replay_demo.py")],
    "3": [("create_db", "src/analytics/create_db.py"),
          ("load_occupancy", "src/analytics/load_occupancy.py"),
          ("indicators", "src/analytics/indicators.py"),
          ("inject_errors", "src/analytics/inject_errors.py"),
          ("validate_injection", "src/analytics/validate_injection.py")],
    "4": [("make_time_splits", "src/analytics/make_time_splits.py")]
         + [(f"{s}_{src}", f"src/forecasting/{s}.py {src}") for src in ["true", "detector"]
            for s in ["baselines", "prophet_model", "lgbm_model", "dm_test"]]
         + [("save_forecasts", "src/forecasting/save_forecasts.py")],
    "5": [("make_campus_calendar", "src/recommender/make_campus_calendar.py"),
          ("try_recommend", "src/recommender/try_recommend.py"),
          ("rsr", "src/recommender/rsr.py"),
          ("simulate", "src/recommender/simulate.py")],
    "6": [("end_to_end", "src/evaluation/end_to_end.py")],
    "7": [("make_figures", "src/evaluation/make_figures.py"),
          ("tests", "-m pytest -q tests")],
}


def run(name, cmd):
    log = ROOT / "results" / "logs" / f"{name}.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"-> {name}: python {cmd}", flush=True)
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.run([sys.executable, *cmd.split()], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    secs = time.time() - t0
    if p.returncode != 0:
        print(f"   FAILED after {secs:.0f} s. Last lines of {log.relative_to(ROOT)}:")
        print("   " + "\n   ".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]))
        sys.exit(1)
    print(f"   ok ({secs:.0f} s), output in {log.relative_to(ROOT)}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args == ["--list"]:
        for ph, steps in PHASES.items():
            print(f"Phase {ph}: " + ", ".join(n for n, _ in steps))
        sys.exit(0)
    for ph in args:
        if ph not in PHASES:
            sys.exit(f"Unknown phase {ph}. Choose from: {', '.join(PHASES)}")
        for name, cmd in PHASES[ph]:
            run(name, cmd)
    print("All steps finished.")
