#!/usr/bin/env python3
"""Compute RGB channel mean and standard deviation from image CSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


def read_image_paths(csv_paths):
    for csv_path in csv_paths:
        with open(csv_path, newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                yield Path(row[0])


def compute_stats(image_paths):
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    image_count = 0
    skipped = 0

    for image_path in image_paths:
        try:
            img = Image.open(image_path).convert("RGB")
        except (OSError, FileNotFoundError) as exc:
            skipped += 1
            print(f"Skipping {image_path}: {exc}")
            continue

        arr = np.asarray(img, dtype=np.float64) / 255.0
        pixels = arr.reshape(-1, 3)

        channel_sum += pixels.sum(axis=0)
        channel_sq_sum += np.square(pixels).sum(axis=0)
        pixel_count += pixels.shape[0]
        image_count += 1

    if pixel_count == 0:
        raise RuntimeError("No valid pixels found. Check the CSV paths and image files.")

    mean = channel_sum / pixel_count
    variance = channel_sq_sum / pixel_count - np.square(mean)
    std = np.sqrt(np.maximum(variance, 0.0))

    return mean, std, image_count, pixel_count, skipped


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute RGB mean/std for torchvision.transforms.Normalize."
    )
    parser.add_argument(
        "csv",
        nargs="+",
        help="One or more CSV files whose first column contains image paths.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    csv_paths = [Path(path) for path in args.csv]
    mean, std, image_count, pixel_count, skipped = compute_stats(read_image_paths(csv_paths))

    print(f"Images used: {image_count}")
    print(f"Pixels used: {pixel_count}")
    print(f"Images skipped: {skipped}")
    print("mean:", tuple(float(f"{x:.6f}") for x in mean))
    print("std:", tuple(float(f"{x:.6f}") for x in std))


if __name__ == "__main__":
    main()
