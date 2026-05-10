#!/usr/bin/env python3
"""Generate friction CSV files from RSCD labels using a hand-designed mapping.

The RSCD dataset defines each class as a combination of:
* friction level: dry, wet, water, fresh snow, melted snow, ice
* road material: asphalt, concrete, dirt/mud, gravel
* unevenness: smooth, slight unevenness, severe unevenness

The goal here is not to reproduce the old CSV values, but to convert those
fine-grained labels into a consistent friction target that is easy to explain:

* the friction level provides the base value
* road material adjusts the base up or down
* unevenness gives a smaller correction when it is annotated
* fresh snow, melted snow, and ice do not have material/unevenness labels
* dirt/mud and gravel do not have unevenness labels

The output format matches the training code:

    /abs/path/to/image.jpg,0.82
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Iterable, Optional


SPLITS = {
    "train": "train",
    "val": "vali_20k",
    "test": "test_50k",
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


BASE_FRICTION = {
    "dry": 0.84,
    "wet": 0.52,
    "water": 0.34,
    "fresh-snow": 0.24,
    "melted-snow": 0.20,
    "ice": 0.12,
}

SURFACE_OFFSET = {
    "concrete": 0.02,
    "asphalt": 0.00,
    "gravel": -0.10,
    "mud": -0.16,
}

TEXTURE_OFFSET = {
    "smooth": 0.02,
    "slight": 0.00,
    "severe": -0.02,
}


def normalize_text(text: str) -> str:
    return text.lower().replace("_", "-").replace(" ", "-")


def infer_label_from_path(path: Path) -> Optional[str]:
    normalized_parts = [normalize_text(part) for part in path.parts]
    normalized_name = normalize_text(path.name)
    candidates = [
        "fresh-snow",
        "melted-snow",
        "dry-concrete-smooth",
        "dry-concrete-slight",
        "dry-concrete-severe",
        "dry-asphalt-smooth",
        "dry-asphalt-slight",
        "dry-asphalt-severe",
        "dry-gravel",
        "dry-mud",
        "wet-concrete-smooth",
        "wet-concrete-slight",
        "wet-concrete-severe",
        "wet-asphalt-smooth",
        "wet-asphalt-slight",
        "wet-asphalt-severe",
        "wet-gravel",
        "wet-mud",
        "water-concrete-smooth",
        "water-concrete-slight",
        "water-concrete-severe",
        "water-asphalt-smooth",
        "water-asphalt-slight",
        "water-asphalt-severe",
        "water-gravel",
        "water-mud",
        "ice",
    ]

    for key in candidates:
        key_norm = normalize_text(key)
        if any(key_norm in part for part in normalized_parts) or key_norm in normalized_name:
            return key_norm
    return None


def estimate_friction(label: str) -> float:
    if label in {"fresh-snow", "melted-snow", "ice"}:
        # These three classes only have the friction-level annotation.
        return BASE_FRICTION[label]

    split = label.split("-")
    if len(split) < 2:
        raise ValueError(f"Unsupported label: {label}")

    weather = split[0]
    surface = split[1]
    texture = split[2] if len(split) >= 3 else None

    if weather not in BASE_FRICTION:
        raise ValueError(f"Unknown weather type in label: {label}")

    friction = BASE_FRICTION[weather]
    friction += SURFACE_OFFSET.get(surface, 0.0)
    # Unevenness is only annotated for asphalt and concrete classes.
    if texture is not None:
        friction += TEXTURE_OFFSET.get(texture, 0.0)

    return max(0.05, min(0.95, friction))


def iter_images(split_root: Path) -> Iterable[Path]:
    if not split_root.exists():
        return []

    subdirs = [p for p in split_root.iterdir() if p.is_dir()]
    if subdirs:
        images = []
        for class_dir in sorted(subdirs):
            images.extend(
                p for p in sorted(class_dir.iterdir())
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            )
        return images

    return [
        p for p in sorted(split_root.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]


def write_csv(rows: list[list[str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def build_rows(split_root: Path, split_name: str, train_jitter: float, seed: int) -> tuple[list[list[str]], int, int]:
    rng = random.Random(seed)
    rows: list[list[str]] = []
    skipped = 0
    matched = 0

    for img_path in iter_images(split_root):
        label = infer_label_from_path(img_path.relative_to(split_root))
        if label is None:
            skipped += 1
            continue

        matched += 1
        friction = estimate_friction(label)
        if split_name == "train" and train_jitter > 0:
            friction = max(0.05, min(0.95, friction + rng.uniform(-train_jitter, train_jitter)))
        rows.append([str(img_path.resolve()), f"{friction:.15g}"])

    return rows, matched, skipped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate RSCD friction CSVs for the friction prediction network."
    )
    parser.add_argument("--dataset-root", required=True, help="Path to the RSCD dataset root.")
    parser.add_argument("--output-dir", default="./data_csv", help="Where to save train.csv/val.csv/test.csv.")
    parser.add_argument("--train-jitter", type=float, default=0.01,
                        help="Random jitter added only to the training labels.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed for jitter sampling.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)

    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    total = 0
    for split_name, folder_name in SPLITS.items():
        split_root = dataset_root / folder_name
        rows, matched, skipped = build_rows(
            split_root=split_root,
            split_name=split_name,
            train_jitter=args.train_jitter,
            seed=args.seed,
        )
        out_path = output_dir / f"{split_name}.csv"
        write_csv(rows, out_path)
        total += matched
        print(f"{split_name}: {matched} rows saved to {out_path}")
        if skipped:
            print(f"{split_name}: skipped {skipped} images without a known label")

    print(f"Done. Total rows: {total}")


if __name__ == "__main__":
    main()
