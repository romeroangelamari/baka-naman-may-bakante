# Baka Naman May Bakante

Study-space occupancy analytics and recommendation system: YOLO people counting, 15-minute occupancy
series, LightGBM/Prophet forecasts, a ranking recommender with soft reservations, and a Streamlit dashboard.
The full step-by-step instructions are in the System Build Guide ("Rebuild v2" tab).

## Folders

| Folder | What is in it |
| --- | --- |
| `src/storage.py` | Database location (SQLite, `app/bakante.db`) and project folders, used by every script |
| `src/detection/` | Phases 1-2: ground truth, splits, YOLO benchmark (run once, scored at every threshold), fine-tuning, speed, replay demo |
| `src/analytics/` | Phase 3: database, ROBOD/SDU loading and cleaning, indicators, error injection and its CO2FISHEYE check, time splits |
| `src/forecasting/` | Phase 4: baselines, Prophet, LightGBM, Diebold-Mariano tests, saving forecasts |
| `src/recommender/` | Phase 5: campus calendar, recommender, RSR, crowd simulation |
| `src/evaluation/` | Phase 6-9: end-to-end analysis, paper figures, load test |
| `src/live/`, `esp32/` | Phase 10: optional live ESP32-CAM pilot |
| `app/` | The Streamlit dashboard (deployed on Streamlit Community Cloud) |
| `tests/` | Automated tests (`python -m pytest -q tests`) |

## Run order

```
python run_pipeline.py 1 2        # detection data and zero-shot benchmark (GPU recommended)
#   fine-tune on Colab: python src/detection/train.py yolo26s.pt   (and the second-best model)
python run_pipeline.py 2b         # add fine-tuned models, test scores, speed, replay demo
python run_pipeline.py 3 4 5 6 7  # database, forecasting, recommender, end-to-end, figures and tests
streamlit run app/Home.py         # the dashboard
```

Every step's output is saved in `results/logs/`. Never commit `.streamlit/secrets.toml`.
