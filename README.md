# Underwater Oyster Detection and Tracking

## Study Background

This repository accompanies the study:

AI-based automated monitoring of the invasive pearl oyster (Pinctada radiata) in the Aegean-eastern Mediterranean Sea using underwater surveys.


Correspondence: Dimitris Politikos (dimpolitik@gmail.com)

### Abstract

This repo supports a proof-of-concept AI-based framework for monitoring the invasive pearl oyster Pinctada radiata using in situ underwater video surveys from the Southern Evoikos Gulf, Greece. The workflow combines YOLOv11 object detection, ByteTrack multi-object tracking, and image-based morphometric estimation to extract oyster abundance and size-related metrics from underwater imagery. The dataset includes material used to train, test, and evaluate the automated detection, tracking, and morphometric analysis pipeline under heterogeneous benthic field conditions.

## Data and Model Access

The model weights and related study data are archived on Zenodo.

- DOI: https://doi.org/10.5281/zenodo.20558746

## End-to-end workflow

1. Running video detection + ByteTrack ID tracking
2. Estimating oyster size, weight, and detection rates from exported metadata
3. Training demo a YOLO model for oyster detection

<p align="center">
  <img src="oyster.jpg" width="800" alt="Underwater oyster survey frame">
</p>

## Project Files

Current main files in this repository:

- **oyster_detection_training.py**: train, validate, and run prediction with Ultralytics YOLO
- **oyster_tracking.py**: track oysters in video and export annotated outputs + CSV metadata
- **oyster_size_weight_analytics.py**: convert tracking metadata into size, weight, and rate analytics
- **dataset.yaml**: YOLO dataset configuration
- **best.pt**: trained YOLO weights for inference/testing
- **Video1.mov**: sample input video
- **requirements.txt**: Python dependencies

## Quick Start

### 1. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Run tracking on sample video

Before running, edit the defaults in oyster_tracking.py to match your machine:

- model_path = "/home/politikos/radiata/runs/detect/radiata-1280/weights/best.pt"
- video_name = "Video1.mov"

These are example paths/names from the study environment and should be changed if your model or video is in a different location.

```bash
python oyster_tracking.py
```

### 3. Run analytics on exported CSV

```bash
python oyster_size_weight_analytics.py
```

## Script Details

### oyster_detection_training.py

Purpose:
- Trains YOLO on your dataset
- Runs validation on train/test splits
- Runs prediction on an image folder for visual inspection

Important configuration inside script:
- MODEL_PATH
- DATA_YAML
- RUN_NAME
- PREDICT_SOURCE
- IMG_SIZE, EPOCHS, BATCH_SIZE

Run:

```bash
python oyster_detection_training.py
```

### oyster_tracking.py

Purpose:
- Runs YOLO inference on video frames
- Uses ByteTrack for persistent object IDs
- Draws bounding boxes and ID labels
- Exports detection metadata for downstream analytics

Key behavior:
- Rows with track IDs that appear 10 times or fewer are filtered out before CSV export

Important configuration inside script (main function):
- model_path
- video_name
- device
- conf
- imgsz

Important:
- model_path and video_name are hard-coded defaults in main(). Update both values before running on your own files.

Outputs:
- out_<video_name>
- frames_<video_name>/
- metadata_<video_name>.csv

Run:

```bash
python oyster_tracking.py
```

### oyster_size_weight_analytics.py

Purpose:
- Reads tracking CSV
- Uses White_box as size reference to compute mm-per-pixel
- Estimates oyster sizes and derived weights
- Builds cumulative unique-oyster curve and interval detection rates

Important configuration inside script:
- CSV_PATH
- FPS
- INTERVAL_SEC
- WHITE_BOX_REAL_SIZE_MM
- OYSTER_CLASS and REFERENCE_CLASS

Typical outputs:
- oyster_sizes_mm_<csv_name>.xlsx
- length_weight_dist_<csv_name>.png
- cum_test.csv
- <INTERVAL_SEC>_secs_cumulative_oysters_vs_time_<csv_name>.png

Run:

```bash
python oyster_size_weight_analytics.py
```

## Expected Metadata CSV Format

The analytics script expects these columns:

- ID
- class
- frame_progress
- width
- height

Note:
- The tracking exporter currently writes frame_idx as the frame column name.
- If needed, rename frame_idx to frame_progress before running analytics, or update the analytics loader to accept both names.

## Environment Notes

- GPU is optional but recommended for speed.
- Training script is configured for CUDA and may need edits for your machine.
- Some paths are currently absolute in scripts and should be updated for your environment.

## Software and Package Citations

To support methodological transparency and reproducibility, cite both software frameworks and core libraries used by the scripts.

### Packages used in this repository

- Python (3.x runtime)
- ultralytics (YOLO)
- torch (PyTorch)
- supervision
- opencv-python (cv2)
- numpy
- pandas
- matplotlib
- PyYAML
- mlflow

### Method-level software attribution

- Object detection: YOLO (Ultralytics implementation)
- Multi-object tracking: ByteTrack
- Video I/O and annotation primitives: OpenCV
- Numerical and tabular analysis: NumPy and pandas
- Plot generation: Matplotlib

### Suggested manuscript text

The automated analysis pipeline was implemented in Python and used Ultralytics YOLO for object detection, ByteTrack for multi-object tracking, OpenCV for video processing and annotation, and NumPy/pandas/Matplotlib for numerical analysis and visualization. The workflow and model/data artifacts are available in this repository and on Zenodo (DOI: https://doi.org/10.5281/zenodo.20558746).

### Suggested software references

Use the following references (or journal-required style equivalents):

1. Ultralytics YOLO repository: https://github.com/ultralytics/ultralytics
2. Zhang Y, Sun P, Jiang Y, et al. ByteTrack: Multi-Object Tracking by Associating Every Detection Box. In: Proceedings of ECCV 2022.
3. Bradski G. The OpenCV Library. Dr. Dobb's Journal of Software Tools. 2000.
4. Paszke A, Gross S, Massa F, et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. In: NeurIPS. 2019.
5. Harris CR, Millman KJ, van der Walt SJ, et al. Array programming with NumPy. Nature. 2020;585:357-362.
6. McKinney W. Data Structures for Statistical Computing in Python. In: Proceedings of the 9th Python in Science Conference. 2010.
7. Hunter JD. Matplotlib: A 2D Graphics Environment. Computing in Science and Engineering. 2007;9(3):90-95.
8. Roboflow Supervision documentation/repository: https://github.com/roboflow/supervision
9. MLflow documentation/repository: https://mlflow.org/ and https://github.com/mlflow/mlflow
10. PyYAML documentation/repository: https://pyyaml.org/ and https://github.com/yaml/pyyaml

### Reproducibility note

For final submission, include exact package versions from your run environment (for example with pip freeze) in supplementary materials or a reproducibility appendix.

## Troubleshooting

- Could not open video: confirm Video1.mov path and filename.
- Model load error: verify best.pt or MODEL_PATH exists.
- Empty oyster analytics: confirm CSV has Pearl_oyster and White_box detections.
- Column mismatch in analytics: check frame_progress vs frame_idx naming.

