# YOLO Training, Tracking & Video Analytics Repository

## Overview

This repository contains a **simple, end-to-end YOLO workflow** for **oyster detection from underwater video surveys**.

It supports:
1. **Training a YOLO model**
2. **Running object detection + tracking on underwater videos**
3. **Post-processing detections for size estimation, abundance, and rates**

The code is intentionally kept **script-based and explicit**, making it easy to understand, modify, and debug during field-based or research workflows.

---

## Repository Structure

```text
.
├── best.pt                             # Trained YOLO model weights
├── oyster_detection_training.py        # YOLO training + validation + prediction
├── oyster_tracking.py                  # Video inference + object tracking + metadata export
├── oyster_size_weight_analytics.py     # Size estimation, statistics, and plots
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── Video1.mov                          # Example underwater survey video (testing)
└── Video2.mov                          # Example underwater survey video (testing)
```

---

## Test Videos

Two sample underwater videos are included for **testing and validation** of the tracking pipeline:

- **`Video1.mov`**
- **`Video2.mov`**

These can be used directly with `tracking.py` to:
- Verify model performance
- Check tracking stability (ID persistence)
- Validate oyster counts and size estimates

Example:
```bash
python tracking.py
```

Update the `video_name` variable inside `tracking.py` to switch between videos.

---

## Scripts Overview

### 1. `radiata_main.py` — Model Training

Trains a YOLO model using **Ultralytics YOLO**, validates it, and runs predictions for visual inspection.

**What it does:**
- Prints available CUDA devices
- Trains YOLO using a dataset YAML
- Validates on train and test splits
- Runs predictions on a test image folder

**Typical use:**
```bash
python radiata_main.py
```

---

### 2. `tracking.py` — Underwater Video Tracking

Runs inference on underwater survey videos using a trained YOLO model and **ByteTrack**, then:

- Assigns persistent IDs to detected oysters
- Draws bounding boxes and track IDs
- Counts cumulative unique oysters
- Saves:
  - Annotated output video
  - Periodic frames for QA/QC
  - CSV metadata with per-frame detections

**Outputs:**
- `out_<video_name>.mov`
- `frames_<video_name>/`
- `metadata_<video_name>.csv`

**Run:**
```bash
python tracking.py
```

---

### 3. `video_analytics.py` — Oyster Size & Abundance Analysis

Processes metadata produced by `tracking.py` to:

- Estimate oyster size (mm) using a reference object (`White_box`)
- Estimate oyster weight from size
- Generate size and weight distributions
- Compute cumulative oyster counts over time
- Estimate detection rates (oysters / second)

**Outputs include:**
- Excel size tables
- Distribution plots
- Cumulative detection curves

**Run:**
```bash
python video_analytics.py
```

## Installation

```bash
pip install -r requirements.txt
```

---

## Typical Workflow

```text
1. Train model
   → radiata_main.py
        ↓
2. Run detection & tracking on survey videos
   → tracking.py
        ↓
3. Analyze oyster size, abundance & rates
   → video_analytics.py
```

---

## Notes

- Designed for **underwater ecological surveys**
- Multi-GPU training supported via `device=[0,1]`
- Scripts prioritize clarity over abstraction
- Suitable for research, monitoring programs, and experimental analysis
