
# Baka Naman May Bakante
### A Smart Study Space Occupancy Analytics and Recommendation System Using YOLO-Based Computer Vision and Predictive Modeling

**Baka Naman May Bakante** is a smart study space occupancy analytics and recommendation system designed to help students identify available study spaces through computer vision, predictive modeling, and data-driven recommendations.

The project explores the use of YOLO-based object detection for estimating room occupancy, machine learning for forecasting future occupancy, and a recommendation system for identifying suitable study spaces based on predicted availability and room capacity.

This project was developed as an undergraduate capstone project for the **Bachelor of Science in Manufacturing Engineering and Management, specializing in Mechatronics and Robotics**, at De La Salle University – Manila.

---

## Project Overview

Finding an available study space can be challenging, especially during peak academic hours. Students often spend time checking multiple rooms without knowing their current or expected occupancy.

Baka Naman May Bakante aims to address this problem by providing an analytics-driven approach to study space monitoring. Instead of relying solely on current occupancy, the system incorporates historical patterns and predictive modeling to estimate future room availability.

The system consists of three primary components:

1. **Computer Vision-Based Occupancy Detection** – Uses YOLO object detection models to identify and count people in study spaces.
2. **Occupancy Forecasting** – Uses historical occupancy data and machine learning to predict future occupancy at 15-, 30-, and 60-minute intervals.
3. **Study Space Recommendation** – Recommends suitable study spaces based on predicted occupancy, room capacity, and availability.

The project is implemented as a software-based proof of concept using publicly available datasets and virtual study spaces.

## Key Features

- **YOLO Model Benchmarking** – Evaluates YOLOv8, YOLO11, and YOLO26 model variants for person detection and counting.
- **Optimized Inference** – Compares PyTorch and TensorRT FP16 inference performance.
- **Occupancy Analytics** – Presents occupancy trends, room utilization, peak periods, and availability patterns.
- **Predictive Modeling** – Forecasts study space occupancy at multiple future time horizons.
- **Smart Recommendations** – Suggests study spaces based on predicted occupancy and room capacity.
- **Virtual Occupancy Map** – Provides a visual overview of study space availability.
- **Interactive Dashboard** – Presents occupancy analytics, forecasts, and room recommendations through a centralized interface.

## System Architecture

The system follows a data processing pipeline that transforms visual data into actionable study space recommendations.

```mermaid
flowchart TD
    A[Public Study Space Datasets] --> B[Frame Extraction and Preprocessing]
    B --> C[YOLO-Based Person Detection]
    C --> D[Occupancy Estimation]
    D --> E[Occupancy Time-Series Data]
    E --> F[Predictive Modeling]
    F --> G[Future Occupancy Forecasts]
    D --> H[Current Occupancy]
    G --> I[Recommendation Engine]
    H --> I
    J[Room Capacity and Preferences] --> I
    I --> K[Study Space Recommendations]
    D --> L[Analytics Dashboard]
    G --> L
    K --> L
```

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Computer Vision | OpenCV |
| Object Detection | Ultralytics YOLO |
| Deep Learning | PyTorch |
| Model Optimization | NVIDIA TensorRT, FP16 |
| Predictive Modeling | LightGBM |
| Data Processing | Pandas, NumPy |
| Annotation | CVAT |
| Dashboard | Streamlit |
| Development Environment | Jupyter Notebook, Visual Studio Code |
| Hardware | NVIDIA RTX 3050 Laptop GPU |

## Model Evaluation

The project benchmarks different YOLO model families and configurations to evaluate their suitability for study space occupancy estimation.

**Object Detection Models**
- YOLOv8 Nano and Small
- YOLO11 Nano and Small
- YOLO26 Nano and Small

**Inference Configurations**
- PyTorch
- TensorRT FP16

Evaluation considers:
- Person-counting accuracy
- Mean Absolute Error (MAE)
- Inference speed
- Computational efficiency

The final selected configuration was **YOLO26n at 1280 input resolution**, based on the evaluated accuracy and inference performance.

## Predictive Modeling

The system uses historical occupancy observations to forecast future study space occupancy.

**Forecasting horizons:**
- 15 minutes
- 30 minutes
- 60 minutes

Predictions are evaluated against baseline forecasting methods, including:
- Persistence Forecasting
- Seasonal Naive Forecasting

The selected predictive model is LightGBM, which generates occupancy estimates used by the recommendation engine.

## Recommendation System

The recommendation engine evaluates virtual study spaces using their predicted occupancy and configured room capacities.

Study spaces are categorized into four availability levels:

| Status | Description |
|---|---|
| Available | Sufficient remaining capacity |
| Moderately Full | Occupancy is increasing but space remains available |
| Nearly Full | Limited remaining capacity |
| Full | Room has reached its configured capacity |

The system also considers user preferences and distributes recommendations across available study spaces to avoid concentrating users in the same room.

## Dataset Sources

The project uses publicly available datasets for model development and evaluation.

Datasets explored include:

- CEPDOF
- FRIDA
- CO2FISHEYE
- SCUT-HEAD
- RHC
- SDU
- Library Seats

Dataset documentation, original sources, and applicable usage licenses should be consulted before reuse.

## Project Scope and Limitations

This project is developed as an **offline, software-based proof of concept**.

- Uses publicly available datasets rather than live camera feeds.
- Uses virtual study spaces rather than an actual university room deployment.
- Does not perform real-time monitoring of physical study spaces.
- Occupancy forecasts depend on the quality and availability of historical observations.
- Room capacities and preferences are configured within the system.

The system is intended to demonstrate the feasibility of combining computer vision, predictive modeling, and recommendation algorithms for study space occupancy analytics.

## Repository Structure

```text
baka-naman-may-bakante/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
│
├── notebooks/
│   ├── data_exploration/
│   ├── model_training/
│   └── model_evaluation/
│
├── models/
│   ├── detection/
│   └── forecasting/
│
├── src/
│   ├── detection/
│   ├── preprocessing/
│   ├── forecasting/
│   ├── recommendation/
│   └── analytics/
│
├── dashboard/
│
├── results/
│   ├── benchmarks/
│   └── visualizations/
│
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: The directory structure is a suggested organization and should be adjusted to match the actual repository.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/USERNAME/baka-naman-may-bakante.git
cd baka-naman-may-bakante
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**
```bash
venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Dashboard

If the dashboard entry point is `app.py`:

```bash
streamlit run dashboard/app.py
```

*Installation and execution instructions may vary depending on the final repository structure and available model files.*

## Project Results

The final evaluation selected YOLO26n at 1280 input resolution for occupancy estimation.

| Metric | Result |
|---|---:|
| Selected Detection Model | YOLO26n |
| Input Resolution | 1280 × 1280 |
| Macro Counting MAE | 9.72 people/frame |
| TensorRT FP16 Inference | 8.6 ms/frame |
| Laptop CPU Inference | 638 ms/frame |
| Forecasting Model | LightGBM |
| Forecasting Horizon | 15, 30, and 60 minutes |

The system also includes six virtual study spaces with occupancy analytics covering an 8:00 AM–8:00 PM operating period.

*Results are based on the project's evaluated datasets and experimental setup. They should not be interpreted as guaranteed real-world deployment performance.*

## Future Improvements

Potential extensions of the project include:

- Integration with actual study space camera systems.
- Real-time occupancy monitoring and dashboard updates.
- Deployment on edge computing hardware.
- Integration with university room reservation systems.
- Further optimization of detection and forecasting models.
- Evaluation using actual university study space occupancy data.

## Academic Project

**Baka Naman May Bakante**  
An Undergraduate Capstone Project  
De La Salle University – Manila  
Gokongwei College of Engineering  
Manufacturing Engineering and Management Department

**Specialization:** Mechatronics and Robotics

---

*Developed for academic and research purposes.*
