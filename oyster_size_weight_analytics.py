"""
Analyze YOLO+tracking metadata exported to CSV:
- Estimate oyster sizes in mm using a White_box reference object.
- Export sizes to Excel.
- Plot oyster size distribution and derived weight distribution.
- Plot cumulative unique oyster IDs over time, with detection rate annotations.

Assumptions:
- CSV contains columns: ID, class, frame_progress (or frame_idx), width, height
- White_box is a reference object with known real size (e.g., 90 mm).
- Oyster size proxy is max(width, height) averaged per track ID.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# -----------------------------
# Configuration / Constants
# -----------------------------

VIDEO_TITLE = "Video-2"
CSV_PATH = Path("metadata_Video2.mov.csv")

FPS = 29.97  # use your actual FPS
INTERVAL_SEC = 5  # bin size for detection rate
WHITE_BOX_REAL_SIZE_MM = 90.0  # reference size in millimeters

OYSTER_CLASS = "Pearl_oyster"
REFERENCE_CLASS = "White_box"

# Weight-length model (your empirical formula)
WEIGHT_A = 0.0015
WEIGHT_B = 2.6628

# -----------------------------
# Setup
# -----------------------------


def setup_logger(level: int = logging.INFO) -> None:
    """Configure logging format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


# -----------------------------
# Loading / Validation
# -----------------------------


def load_metadata(csv_path: Path) -> pd.DataFrame:
    """
    Load the metadata CSV and perform minimal column validation.
    """
    df = pd.read_csv(csv_path)

    required_cols = {"ID", "class", "frame_progress", "width", "height"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    return df


# -----------------------------
# Reference scaling (mm per pixel)
# -----------------------------


def compute_mm_per_pixel(df: pd.DataFrame) -> Tuple[float, pd.DataFrame]:
    """
    Compute mm-per-pixel using the average size of the reference object class.

    Returns:
        mm_per_pixel: conversion ratio (mm / pixel)
        stats_df: min/max/mean stats for reference width/height
    """
    ref_df = df[df["class"] == REFERENCE_CLASS].copy()
    if ref_df.empty:
        raise ValueError(f"No rows found for reference class '{REFERENCE_CLASS}'")

    stats_df = ref_df[["width", "height"]].agg(["min", "max", "mean"])

    mean_width_px = ref_df["width"].mean()
    mean_height_px = ref_df["height"].mean()
    mean_size_px = (mean_width_px + mean_height_px) / 2.0

    if mean_size_px <= 0:
        raise ValueError("Reference object mean pixel size is invalid (<= 0).")

    mm_per_pixel = WHITE_BOX_REAL_SIZE_MM / mean_size_px
    return mm_per_pixel, stats_df


# -----------------------------
# Oyster size estimation
# -----------------------------


def compute_oyster_sizes_mm(df: pd.DataFrame, mm_per_pixel: float) -> pd.Series:
    """
    Estimate oyster size (mm) per unique track ID.

    Size proxy:
        per detection: max(width, height)
        per ID: mean of the proxy over all frames
        convert: pixels -> mm
    """
    oyster_df = df[df["class"] == OYSTER_CLASS].copy()
    if oyster_df.empty:
        raise ValueError(f"No rows found for oyster class '{OYSTER_CLASS}'")

    # Avoid SettingWithCopy by using assign
    oyster_df = oyster_df.assign(
        max_width_height=oyster_df[["width", "height"]].max(axis=1)
    )

    # Mean proxy size per unique oyster ID
    avg_size_px = oyster_df.groupby("ID")["max_width_height"].mean()

    # Convert to mm
    avg_size_mm = avg_size_px * mm_per_pixel
    return avg_size_mm


def compute_oyster_weights_g(size_mm: pd.Series) -> np.ndarray:
    """
    Convert oyster size (mm) to weight (g) using empirical model:
        weight = A * size^B
    """
    return WEIGHT_A * (size_mm.values**WEIGHT_B)


# -----------------------------
# Outputs (Excel + plots)
# -----------------------------


def export_sizes_to_excel(size_mm: pd.Series, output_path: Path) -> None:
    """
    Save the estimated oyster sizes to an Excel file.
    """
    df_out = pd.DataFrame({"avg_sizes_mm": size_mm})
    df_out.to_excel(output_path, index=False)


def plot_size_and_weight_histograms(
    sizes_mm: pd.Series,
    weights_g: np.ndarray,
    output_path: Path,
) -> None:
    """
    Save a figure with:
    - histogram of oyster sizes (mm)
    - histogram of derived weights (g)
    """
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(16, 5))

    axes[0].hist(sizes_mm, edgecolor="black")
    axes[0].set_xlabel("Size (mm)")
    axes[0].set_ylabel("Frequency")
    axes[0].grid(True)

    axes[1].hist(weights_g, edgecolor="black")
    axes[1].set_xlabel("Weight (g)")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(True)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


# -----------------------------
# Cumulative unique IDs over time
# -----------------------------


def compute_cumulative_unique_ids(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """
    Compute cumulative unique tracked IDs over frames and convert to time.

    Notes:
    - Drops placeholder ID -999 if present.
    - This version counts unique IDs across ALL classes in df.
      If you want oysters only, filter df beforehand.
    """
    df_sorted = df.sort_values("frame_progress").copy()

    # Remove placeholder rows if used in your pipeline
    df_sorted = df_sorted[df_sorted["ID"] != -999]

    seen_ids: set[int] = set()
    cumulative_rows = []

    for frame, group in df_sorted.groupby("frame_progress"):
        seen_ids.update(group["ID"].unique())
        cumulative_rows.append((frame, len(seen_ids)))

    cumulative_df = pd.DataFrame(cumulative_rows, columns=["Frame", "Cumulative_IDs"])
    cumulative_df["Time_sec"] = cumulative_df["Frame"] / fps
    return cumulative_df


def compute_detection_rate(
    cumulative_df: pd.DataFrame,
    interval_sec: int,
) -> pd.DataFrame:
    """
    Bin cumulative curve into fixed time windows and estimate detection rate.
    """
    df = cumulative_df.copy()
    df["Time_bin"] = (df["Time_sec"] // interval_sec) * interval_sec

    rate_df = df.groupby("Time_bin", as_index=False).agg(
        Cum_start=("Cumulative_IDs", "first"),
        Cum_end=("Cumulative_IDs", "last"),
    )

    rate_df["New_oysters"] = rate_df["Cum_end"] - rate_df["Cum_start"]
    rate_df["Rate_per_sec"] = rate_df["New_oysters"] / interval_sec
    return rate_df


def plot_cumulative_with_rates(
    cumulative_df: pd.DataFrame,
    rate_df: pd.DataFrame,
    interval_sec: int,
    title: str,
    output_path: Path,
) -> None:
    """
    Plot cumulative IDs over time and annotate interval detection rates.
    """
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        cumulative_df["Time_sec"],
        cumulative_df["Cumulative_IDs"],
        linewidth=2,
        label="Cumulative number of oysters",
    )

    ax.set_xlabel("Time (seconds)", fontsize=12)
    ax.set_ylabel("Number of oysters", fontsize=12)
    ax.legend(loc="upper left")

    # Vertical guide lines every interval_sec
    max_time = float(cumulative_df["Time_sec"].max())
    for t in np.arange(0, max_time + interval_sec, interval_sec):
        ax.axvline(t, linestyle="-", alpha=0.3)

    ax.set_xticks(np.arange(0, max_time + interval_sec, interval_sec))
    ax.set_title(title)

    # Annotate detection rate text at each interval
    for _, row in rate_df.iterrows():
        # Find the first cumulative value at/after this time bin
        mask = cumulative_df["Time_sec"] >= row["Time_bin"]
        if not mask.any():
            continue
        y_val = cumulative_df.loc[mask, "Cumulative_IDs"].iloc[0]

        ax.text(
            row["Time_bin"] + interval_sec / 2.0,
            y_val + 1,
            f"{row['Rate_per_sec']:.2f} /s",
            ha="center",
            va="bottom",
            fontsize=9,
            color="black",
            alpha=0.8,
        )

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


# -----------------------------
# Main
# -----------------------------


def main() -> None:
    setup_logger(logging.INFO)

    logging.info("Loading CSV: %s", CSV_PATH)
    df = load_metadata(CSV_PATH)

    # Basic uniqueness info (kept from your script, but made explicit)
    unique_counts = df.nunique()
    logging.info("Unique counts per column:\n%s", unique_counts)

    # Compute reference scaling
    mm_per_pixel, ref_stats = compute_mm_per_pixel(df)
    logging.info("Reference stats (White_box):\n%s", ref_stats)
    logging.info("Computed mm_per_pixel = %.6f", mm_per_pixel)

    # Oyster sizes & weights
    sizes_mm = compute_oyster_sizes_mm(df, mm_per_pixel)
    weights_g = compute_oyster_weights_g(sizes_mm)

    excel_out = Path(f"oyster_sizes_mm_{CSV_PATH.name}.xlsx")
    export_sizes_to_excel(sizes_mm, excel_out)
    logging.info("Wrote Excel: %s", excel_out)

    hist_out = Path(f"length_weight_dist_{CSV_PATH.name}.png")
    plot_size_and_weight_histograms(sizes_mm, weights_g, hist_out)
    logging.info("Wrote histogram figure: %s", hist_out)

    # Cumulative unique oysters over time:
    # IMPORTANT: Your original cumulative logic used df (all classes).
    # If you want ONLY oysters, filter here:
    df_oyster_only = df[df["class"] == OYSTER_CLASS].copy()
    cumulative_df = compute_cumulative_unique_ids(df_oyster_only, FPS)

    cum_csv = Path("cum_test.csv")
    cumulative_df.to_csv(cum_csv, index=False)
    logging.info("Wrote cumulative CSV: %s", cum_csv)

    rate_df = compute_detection_rate(cumulative_df, INTERVAL_SEC)

    cum_plot_out = Path(
        f"{INTERVAL_SEC}_secs_cumulative_oysters_vs_time_{CSV_PATH.name}.png"
    )
    plot_cumulative_with_rates(
        cumulative_df=cumulative_df,
        rate_df=rate_df,
        interval_sec=INTERVAL_SEC,
        title=VIDEO_TITLE,
        output_path=cum_plot_out,
    )
    logging.info("Wrote cumulative plot: %s", cum_plot_out)


if __name__ == "__main__":
    main()
