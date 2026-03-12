# Road Damage Detection - YOLOv8 Data Pipeline

A complete **data engineering pipeline** for road damage detection using YOLOv8. This project processes raw COCO-format annotations, performs exploratory data analysis, validates data quality, and converts everything into YOLO-ready format for training object detection models.

> Detect **Potholes** and **Net Cracks** in road surface imagery using deep learning.

---

## Sample Detection

![Road Damage Detection - Sample 1](visualizations/viz_n00127-2023-10-11_10-49-19-189.jpg)

![Road Damage Detection - Sample 2](visualizations/viz_n00135-2023-10-11_10-15-36-671.jpg)

*Bounding box visualizations showing detected road damage categories (Red: Pothole, Blue: Net Crack)*

---

## Dataset Overview

| Metric | Value |
|--------|-------|
| **Damage Classes** | 2 (Pothole, Net Crack) |
| **Annotation Format** | COCO JSON → YOLO TXT |
| **Train/Val Split** | 80/20 (stratified) |
| **Pipeline Steps** | 5 (Validate → Split → EDA → Convert → Re-validate) |

### Category Distribution

![Category Distribution](reports/01_category_distribution.png)

*Annotation count breakdown by damage type across the dataset*

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    pipeline.py                          │
│                                                         │
│   Step 1: Data Validation    (data_validator.py)        │
│       ↓                                                 │
│   Step 2: Train/Val Split    (train_val_split.py)       │
│       ↓                                                 │
│   Step 3: EDA Report         (eda_report.py)            │
│       ↓                                                 │
│   Step 4: COCO → YOLO        (coco_to_yolo.py)         │
│       ↓                                                 │
│   Step 5: Post Validation    (data_validator.py)        │
└─────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
road-damage-detection/
├── pipeline.py                 # Orchestrator - runs the full pipeline
├── data_validator.py           # Data quality checks & validation gates
├── train_val_split.py          # Stratified train/val splitting
├── eda_report.py               # Generates EDA charts & visualizations
├── coco_to_yolo.py             # COCO JSON → YOLO format converter
├── bbox_visualizer.py          # Draws bounding boxes on sample images
├── dataset_analyzer.py         # Dataset statistics & analysis
├── yolo_dataset/
│   ├── dataset.yaml            # YOLOv8 training configuration
│   └── labels/
│       ├── train/              # YOLO .txt label files (train)
│       └── val/                # YOLO .txt label files (val)
├── reports/                    # Generated EDA charts (PNGs)
├── visualizations/             # Bbox visualization samples
└── logs/                       # Pipeline execution logs
```

---

## Quick Start

### Prerequisites

```bash
pip install matplotlib numpy Pillow
```

### Run the Full Pipeline

```bash
python pipeline.py
```

This executes all 5 steps sequentially with logging. You can customize:

```bash
python pipeline.py --val_ratio 0.2 --seed 42
python pipeline.py --skip_split --skip_eda    # skip specific steps
```

### Run Individual Scripts

```bash
# Analyze dataset statistics
python dataset_analyzer.py

# Validate data quality
python data_validator.py

# Split into train/val (stratified)
python train_val_split.py --val_ratio 0.2

# Generate EDA report charts
python eda_report.py

# Convert COCO annotations to YOLO format
python coco_to_yolo.py --output yolo_dataset

# Visualize bounding boxes on sample images
python bbox_visualizer.py --num 10 --split train
```

---

## Pipeline Components

### 1. Data Validator (`data_validator.py`)
Runs comprehensive quality checks before and after processing:
- Schema validation (COCO JSON structure)
- Orphan image detection (files on disk without annotations)
- Bbox sanity checks (zero-area, out-of-bounds)
- Duplicate detection (image filenames, annotation IDs)
- Class imbalance warnings

### 2. Train/Val Splitter (`train_val_split.py`)
- **Stratified splitting** by dominant damage category per image
- Ensures balanced class distribution across both splits
- Backs up original annotations before overwriting
- No image files are moved or copied

### 3. EDA Report Generator (`eda_report.py`)
Produces 6 publication-ready charts:
- Category distribution (bar chart)
- Annotations per image (histogram)
- Bbox dimensions scatter plot
- Bbox area distribution (log scale)
- Spatial heatmap of damage locations
- Aspect ratio box plots by category

### 4. COCO → YOLO Converter (`coco_to_yolo.py`)
- Converts COCO `[x, y, w, h]` to YOLO `[x_center, y_center, w, h]` (normalized)
- Maps COCO category IDs to 0-indexed YOLO class IDs
- Generates `dataset.yaml` for YOLOv8 training
- Only creates lightweight `.txt` label files (images referenced in-place)

### 5. Bbox Visualizer (`bbox_visualizer.py`)
- Draws color-coded bounding boxes on sample images
- Red = Pothole, Blue = Net Crack
- Useful for visual QA before model training

---

## YOLO Training

After running the pipeline, train YOLOv8 with:

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(data="yolo_dataset/dataset.yaml", epochs=100, imgsz=640)
```

---

## Tech Stack

- **Python 3.8+**
- **Matplotlib** - EDA chart generation
- **Pillow (PIL)** - Image processing & bbox visualization
- **NumPy** - Numerical operations
- **YOLOv8 (Ultralytics)** - Object detection framework

---

## License

This project is open-source and available under the [MIT License](LICENSE).
