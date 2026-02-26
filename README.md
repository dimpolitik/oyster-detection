# YOLO Training, Tracking & Video Analytics Repository

## Overview

This repository contains a YOLO workflow** for **oyster detection from underwater video surveys**.

It supports:
1. **Training a YOLO model**
2. **Running object detection + tracking on underwater videos**
3. **Post-processing detections for size estimation, abundance, and rates**

<p align="center">
  <img src="oyster.jpg" width="800">
</p>

---

## Repository Structure

```text
.

├── oyster_detection_training.py        # YOLO training + validation + prediction
├── oyster_tracking.py                  # Video inference + object tracking + metadata export
├── oyster_size_weight_analytics.py     # Size estimation, statistics, and plots
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
```

---

## Trained YOLO model & Test Videos

The trained model and two sample underwater videos are included for **testing** of the tracking pipeline:
- **`best.pt`**
- **`Video1.mov`**
- **`Video2.mov`**

These can be used directly with `tracking.py` to:
- Verify model performance
- Check tracking stability (ID persistence)
- Validate oyster counts and size estimates

The three files can be found [here](https://drive.google.com/drive/folders/1HTfOBqMBD0nfqikrCckFE_zD34JN1SFf?usp=sharing).

Example:
```bash
python tracking.py
```

Update the `video_name` variable inside `tracking.py` to switch between videos.

---

## Scripts Overview

### 1. `oyster_detetction_training.py` — Model Training

Trains a YOLO model using **Ultralytics YOLO**, validates it, and runs predictions for visual inspection.

**What it does:**
- Prints available CUDA devices
- Trains YOLO using a dataset YAML
- Validates on train and test splits
- Runs predictions on a test image folder

**Typical use:**
```bash
python royster_detetction_training.py
```

---

### 2. `oyster_tracking.py` — Underwater Video Tracking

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
python oyster_tracking.py
```

---

### 3. `oyster_size_weight_analytics.py` — Oyster Size & Abundance Analysis

Processes metadata produced by `oyster_tracking.py` to:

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
python oyster_size_weight_analytics.py.py
```

## Installation

```bash
pip install -r requirements.txt
```