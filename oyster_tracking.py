"""
Track objects in a video using Ultralytics YOLO + Supervision ByteTrack,
write an annotated output video, save periodic frames, and export detection
metadata to CSV.

Notes:
- This expects a YOLO detect model at MODEL_PATH.
- It uses supervision's Detections + ByteTrack.
- It counts unique tracker IDs cumulatively across frames.
"""

from __future__ import annotations

import csv
import logging
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import cv2 as cv
import supervision as sv
from ultralytics import YOLO

# -----------------------------
# Configuration / Constants
# -----------------------------

# If you trained with these classes, keep them aligned with your training config.
CLASS_NAMES = [
    "Pearl_oyster",
    "Seagrass",
    "Rocks",
    "Brick",
    "Sea_urchin",
    "White_box",
    "Sponge",
    "Lead",
]

# Visual settings
BOX_THICKNESS = 8
LABEL_FONT = cv.FONT_HERSHEY_SIMPLEX
ID_FONT_SCALE = 1.5
ID_TEXT_THICKNESS = 3

# Output settings
DEFAULT_CODEC = "mp4v"
SAVE_FRAME_EVERY_N_FRAMES = 10  # approx 1 second if fps ~ 10; adjust as needed
WRITE_EVERY_N_FRAMES = 1  # write every frame; increase to drop frames


# -----------------------------
# Data structures
# -----------------------------


@dataclass(frozen=True)
class VideoMeta:
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float


@dataclass(frozen=True)
class DetectionRow:
    track_id: int
    label: str
    frame_idx: int
    x_center: float
    y_center: float
    width: float
    height: float


# -----------------------------
# Utility functions
# -----------------------------


def setup_logger(level: int = logging.INFO) -> None:
    """Configure the root logger."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def get_video_capture(video_path: str | Path) -> cv.VideoCapture:
    """Create a video capture and validate it opened."""
    cap = cv.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    return cap


def get_video_meta(cap: cv.VideoCapture) -> VideoMeta:
    """Read video metadata from an already-open cv.VideoCapture."""
    width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv.CAP_PROP_FPS))
    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))

    # Guard against invalid fps.
    duration_sec = (total_frames / fps) if fps and fps > 0 else 0.0

    return VideoMeta(
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration_sec=duration_sec,
    )


def make_video_writer(
    output_path: str | Path,
    fps: float,
    width: int,
    height: int,
    codec: str = DEFAULT_CODEC,
) -> cv.VideoWriter:
    """Create a cv.VideoWriter with requested properties."""
    fourcc = cv.VideoWriter_fourcc(*codec)
    writer = cv.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for: {output_path}")
    return writer


def draw_track_id_box(
    frame,
    text: str,
    x: int,
    y: int,
    text_color: Tuple[int, int, int] = (255, 0, 0),
    bg_color: Tuple[int, int, int] = (255, 255, 255),
) -> None:
    """
    Draw track ID label with a filled background rectangle for readability.
    """
    (tw, th), baseline = cv.getTextSize(
        text, LABEL_FONT, ID_FONT_SCALE, ID_TEXT_THICKNESS
    )

    # Put text slightly above the bbox top-left corner
    text_x = x
    text_y = max(y - 25, th + baseline + 2)

    # Background rectangle coordinates
    rect_x1 = text_x
    rect_y1 = text_y - th - baseline
    rect_x2 = text_x + tw
    rect_y2 = text_y + baseline

    cv.rectangle(frame, (rect_x1, rect_y1), (rect_x2, rect_y2), bg_color, -1)
    cv.putText(
        frame,
        text,
        (text_x, text_y),
        LABEL_FONT,
        ID_FONT_SCALE,
        text_color,
        ID_TEXT_THICKNESS,
        cv.LINE_AA,
    )


def xyxy_to_xywh_center(
    x1: float, y1: float, x2: float, y2: float
) -> Tuple[float, float, float, float]:
    """Convert xyxy box to (x_center, y_center, w, h)."""
    x_center = (x1 + x2) / 2.0
    y_center = (y1 + y2) / 2.0
    w = x2 - x1
    h = y2 - y1
    return x_center, y_center, w, h


# -----------------------------
# Core processing
# -----------------------------


def process_video(
    video_path: str | Path,
    model_path: str | Path,
    device: int | str = 0,
    conf: float = 0.1,
    imgsz: int = 1280,
    save_video: bool = True,
    save_frames: bool = True,
) -> Tuple[list[DetectionRow], list[Tuple[int, int]], Path, Path]:
    """
    Run detection + tracking across a video.

    Returns:
        detection_rows: list of DetectionRow (one per detection per frame)
        cumulative_counts: list of (frame_idx, cumulative_unique_ids)
        output_video_path: where annotated video is written
        frames_dir: directory where frames are saved
    """
    video_path = Path(video_path)
    model_path = Path(model_path)

    cap = get_video_capture(video_path)
    meta = get_video_meta(cap)

    logging.info("Video: %s", video_path.name)
    logging.info(
        "Resolution: %dx%d | FPS: %.3f | Frames: %d | Duration: %.2f sec (%.2f min)",
        meta.width,
        meta.height,
        meta.fps,
        meta.total_frames,
        meta.duration_sec,
        meta.duration_sec / 60.0,
    )

    # Supervision video info (used mainly for ByteTrack frame_rate)
    video_info = sv.VideoInfo.from_video_path(str(video_path))

    # Load YOLO model
    model = YOLO(str(model_path))

    # Tracker and annotators
    byte_tracker = sv.ByteTrack(frame_rate=video_info.fps)

    bbox_annotator = sv.BoundingBoxAnnotator(
        thickness=BOX_THICKNESS,
        color=sv.Color.BLUE,
    )

    # Output paths
    output_video_path = video_path.with_name(f"out_{video_path.name}")
    frames_dir = video_path.with_name(f"frames_{video_path.name}")
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Create output writer (match input fps to keep timing correct)
    writer: Optional[cv.VideoWriter] = None
    if save_video:
        writer = make_video_writer(output_video_path, meta.fps, meta.width, meta.height)

    detection_rows: list[DetectionRow] = []
    cumulative_ids: set[int] = set()
    cumulative_counts: list[Tuple[int, int]] = []

    frame_progress = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # frame index: CAP_PROP_POS_FRAMES returns "next frame index", so subtract 1.
            frame_idx = int(cap.get(cv.CAP_PROP_POS_FRAMES)) - 1

            # YOLO inference; stream=True returns a generator
            results_iter = model.predict(
                frame,
                imgsz=imgsz,
                stream=True,
                device=device,
                conf=conf,
                verbose=False,
            )

            # Get the single Results object from the generator
            results = None
            for r in results_iter:
                results = r
                break

            if results is None:
                # Very unlikely, but safe.
                logging.warning("No results returned at frame %d", frame_idx)
                if writer and frame_progress % WRITE_EVERY_N_FRAMES == 0:
                    writer.write(frame)
                frame_progress += 1
                continue

            detections = sv.Detections.from_ultralytics(results)
            detections = byte_tracker.update_with_detections(detections)

            # Track IDs can contain None; only keep valid integers.
            tracker_ids = [int(tid) for tid in detections.tracker_id if tid is not None]
            cumulative_ids.update(tracker_ids)
            cumulative_counts.append((frame_idx, len(cumulative_ids)))

            # If nothing detected, optionally still write the raw frame and add a placeholder row.
            if len(detections) == 0:
                detection_rows.append(
                    DetectionRow(
                        track_id=-999,
                        label="no-detection",
                        frame_idx=frame_idx,
                        x_center=0.0,
                        y_center=0.0,
                        width=0.0,
                        height=0.0,
                    )
                )
                if writer and frame_progress % WRITE_EVERY_N_FRAMES == 0:
                    writer.write(frame)
                frame_progress += 1
                continue

            # Annotate frame
            annotated = bbox_annotator.annotate(
                scene=frame.copy(), detections=detections
            )

            # Add a simple overlay showing cumulative unique IDs.
            cv.putText(
                annotated,
                f"#Oysters: {len(cumulative_ids)}",
                (100, 300),
                LABEL_FONT,
                2.5,
                (255, 0, 0),
                4,
                cv.LINE_AA,
            )

            # Extract per-detection data
            boxes = detections.xyxy
            class_ids = detections.class_id
            tracker_ids_full = detections.tracker_id  # may include None

            for box, class_id, track_id in zip(boxes, class_ids, tracker_ids_full):
                if track_id is None:
                    # If tracker doesn't assign an ID, skip exporting it
                    continue

                x1, y1, x2, y2 = map(float, box)
                x_center, y_center, bw, bh = xyxy_to_xywh_center(x1, y1, x2, y2)

                # Map class_id to name safely
                class_idx = int(class_id)
                label = (
                    CLASS_NAMES[class_idx]
                    if 0 <= class_idx < len(CLASS_NAMES)
                    else f"class_{class_idx}"
                )

                detection_rows.append(
                    DetectionRow(
                        track_id=int(track_id),
                        label=label,
                        frame_idx=frame_idx,
                        x_center=round(x_center, 2),
                        y_center=round(y_center, 2),
                        width=round(bw, 2),
                        height=round(bh, 2),
                    )
                )

                # Draw track ID label near top-left bbox corner
                draw_track_id_box(
                    annotated,
                    text=f"ID:{int(track_id)}",
                    x=int(x1),
                    y=int(y1),
                )

            # Write output video / save periodic frames
            if writer and frame_progress % WRITE_EVERY_N_FRAMES == 0:
                writer.write(annotated)

            if save_frames and frame_progress % SAVE_FRAME_EVERY_N_FRAMES == 0:
                frame_file = frames_dir / f"frame_{frame_progress:05d}.png"
                cv.imwrite(str(frame_file), annotated)

            frame_progress += 1
            if meta.total_frames > 0 and frame_progress % 50 == 0:
                pct = 100.0 * frame_progress / meta.total_frames
                logging.info(
                    "Progress: %.2f%% (%d / %d)", pct, frame_progress, meta.total_frames
                )

    finally:
        cap.release()
        if writer:
            writer.release()

    return detection_rows, cumulative_counts, output_video_path, frames_dir


def write_csv(rows: Sequence[DetectionRow], csv_path: str | Path) -> None:
    """Write detection rows to CSV with a header."""
    csv_path = Path(csv_path)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["ID", "class", "frame_idx", "x_center", "y_center", "width", "height"]
        )
        for r in rows:
            writer.writerow(
                [
                    r.track_id,
                    r.label,
                    r.frame_idx,
                    r.x_center,
                    r.y_center,
                    r.width,
                    r.height,
                ]
            )


def summarize_id_counts(rows: Sequence[DetectionRow]) -> Counter:
    """Count how many times each track_id appears in the exported rows."""
    return Counter(r.track_id for r in rows)


# -----------------------------
# Main entry
# -----------------------------


def main() -> None:
    setup_logger(logging.INFO)

    model_path = "/home/politikos/radiata/runs/detect/radiata-1280/weights/best.pt"
    video_name = "Video2.mov"

    rows, cumulative_counts, output_video, frames_dir = process_video(
        video_path=video_name,
        model_path=model_path,
        device=1,  # change as needed
        conf=0.1,
        imgsz=1280,
        save_video=True,
        save_frames=True,
    )

    csv_path = Path(video_name).with_name(f"metadata_{Path(video_name).name}.csv")
    write_csv(rows, csv_path)

    id_counts = summarize_id_counts(rows)
    logging.info("Wrote CSV: %s", csv_path)
    logging.info("Wrote video: %s", output_video)
    logging.info("Saved frames in: %s", frames_dir)
    logging.info(
        "Unique track IDs (excluding -999): %d",
        len([k for k in id_counts.keys() if k >= 0]),
    )


if __name__ == "__main__":
    main()
