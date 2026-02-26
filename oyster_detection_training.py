# -*- coding: utf-8 -*-
"""
YOLO training + validation + prediction script for oyster detection.

"""

import os

import torch
from ultralytics import YOLO

# --------------------------------------------------
# GPU / CUDA information
# --------------------------------------------------

for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"CUDA:{i} | {props.name} | " f"{props.total_memory / 1024 ** 2:.0f} MB")

if torch.cuda.is_available():
    print(f"Using CUDA with {torch.cuda.device_count()} GPU(s)")
    print("Primary device:", torch.cuda.get_device_name(0))
    device = "cuda"
else:
    print("CUDA not available, using CPU")
    device = "cpu"


# --------------------------------------------------
# Environment fixes (use only if needed)
# --------------------------------------------------

# Avoid MKL / OpenMP duplicate library issues on some systems
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# --------------------------------------------------
# Training configuration
# --------------------------------------------------

CONF = 0.1
IMG_SIZE = 1280
EPOCHS = 100
BATCH_SIZE = 16

MODEL_PATH = "./models/yolo11l.pt"
DATA_YAML = "/home/politikos/radiata/dataset.yaml"
RUN_NAME = "radiata-1280"

PREDICT_SOURCE = "/home/politikos/radiata/data_end/test/images"


# --------------------------------------------------
# Load model
# --------------------------------------------------

model = YOLO(MODEL_PATH)


# --------------------------------------------------
# Train
# --------------------------------------------------

model.train(
    data=DATA_YAML,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH_SIZE,
    patience=50,
    name=RUN_NAME,
    flipud=0.0,  # vertical flip (default 0.0)
    fliplr=0.0,  # horizontal flip (default 0.5)
    dropout=0.0,
    exist_ok=True,
    device=[0, 1],  # multi-GPU training
)


# --------------------------------------------------
# Validation
# --------------------------------------------------

metrics_train = model.val(
    split="train",
    conf=CONF,
    batch=8,
    device=0,
)

metrics_test = model.val(
    split="test",
    conf=CONF,
    batch=8,
    device=0,
)


# --------------------------------------------------
# Prediction (visual inspection / misclassifications)
# --------------------------------------------------

model.predict(
    source=PREDICT_SOURCE,
    imgsz=IMG_SIZE,
    conf=CONF,
    save=True,
    device=0,
    batch=8,
)
