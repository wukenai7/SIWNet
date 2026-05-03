import argparse
import csv
import os
import random
from pathlib import Path


SPLITS = {
    "train": "train",
    "val": "vali_20k",
    "test": "test_50k",
}


FRICTION_INTERVALS = {
    "dry-concrete-smooth": (0.84, 0.85),
    "dry-concrete-slight": (0.82, 0.84),
    "dry-concrete-severe": (0.79, 0.81),
    "dry-asphalt-smooth": (0.81, 0.83),
    "dry-asphalt-slight": (0.79, 0.81),
    "dry-asphalt-severe": (0.77, 0.79),
    "dry-gravel": (0.64, 0.66),
    "dry-mud": (0.59, 0.61),

    "wet-concrete-smooth": (0.54, 0.56),
    "wet-concrete-slight": (0.51, 0.53),
    "wet-concrete-severe": (0.49, 0.51),
    "wet-asphalt-smooth": (0.49, 0.51),
    "wet-asphalt-slight": (0.47, 0.49),
    "wet-asphalt-severe": (0.44, 0.46),
    "wet-gravel": (0.39, 0.41),
    "wet-mud": (0.34, 0.36),

    "water-concrete-smooth": (0.37, 0.39),
    "water-concrete-slight": (0.34, 0.36),
    "water-concrete-severe": (0.31, 0.33),
    "water-asphalt-smooth": (0.34, 0.36),
    "water-asphalt-slight": (0.32, 0.34),
    "water-asphalt-severe": (0.29, 0.31),
    "water-gravel": (0.27, 0.29),
    "water-mud": (0.24, 0.26),

    "fresh_snow": (0.24, 0.26),
    "melted_snow": (0.19, 0.21),
    "ice": (0.11, 0.13),
}


def infer_friction(label_name, mode="center", rng=None, jitter=0.0):
    name = label_name.lower()
    for key, interval in FRICTION_INTERVALS.items():
        if key in name:
            low, high = interval
            center = (low + high) / 2.0
            if mode == "center" or jitter <= 0:
                return center
            if rng is None:
                rng = random
            sample_low = max(low, center - jitter)
            sample_high = min(high, center + jitter)
            if sample_low >= sample_high:
                return center
            return rng.uniform(sample_low, sample_high)
    return None


def collect_images(split_root, mode="center", jitter=0.0, seed=1, split_name="train"):
    split_root = Path(split_root)
    rows = []
    skipped = 0
    rng = random.Random(seed)

    if not split_root.exists():
        return rows, skipped

    nested_dirs = [p for p in split_root.iterdir() if p.is_dir()]
    if nested_dirs:
        for class_dir in sorted(nested_dirs):
            class_rng = random.Random(rng.randint(0, 10**9))
            class_friction = infer_friction(
                class_dir.name,
                mode="jitter" if split_name == "train" else mode,
                rng=class_rng,
                jitter=jitter,
            )
            if class_friction is None:
                continue
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    friction = class_friction
                    if split_name == "train" and mode == "jitter" and jitter > 0:
                        friction = infer_friction(
                            class_dir.name,
                            mode="jitter",
                            rng=class_rng,
                            jitter=jitter,
                        )
                    rows.append([str(img_path.resolve()), friction])
    else:
        for img_path in sorted(split_root.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            friction = infer_friction(
                img_path.name,
                mode="jitter" if split_name == "train" else mode,
                rng=rng,
                jitter=jitter,
            )
            if friction is None:
                skipped += 1
                continue
            rows.append([str(img_path.resolve()), friction])

    return rows, skipped


def write_csv(rows, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Generate pseudo friction CSVs for RSCD.")
    parser.add_argument("--dataset-root", required=True, help="Path to the RSCD dataset root")
    parser.add_argument("--output-dir", default="./data_csv", help="Directory to save CSV files")
    parser.add_argument("--train-mode", choices=["center", "jitter"], default="jitter", help="Pseudo-label mode for training split")
    parser.add_argument("--eval-mode", choices=["center", "jitter"], default="center", help="Pseudo-label mode for validation/test splits")
    parser.add_argument("--jitter", type=float, default=0.01, help="Maximum jitter around the class center for pseudo-labels")
    parser.add_argument("--seed", type=int, default=1, help="Random seed for pseudo-label sampling")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)

    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    total = 0
    for split_name, folder_name in SPLITS.items():
        mode = args.train_mode if split_name == "train" else args.eval_mode
        rows, skipped = collect_images(
            dataset_root / folder_name,
            mode=mode,
            jitter=args.jitter,
            seed=args.seed,
            split_name=split_name,
        )
        out_path = output_dir / f"{split_name}.csv"
        write_csv(rows, str(out_path))
        total += len(rows)
        print(f"{split_name}: {len(rows)} rows saved to {out_path}")
        if skipped:
            print(f"{split_name}: skipped {skipped} images without a known label")

    print(f"Done. Total rows: {total}")


if __name__ == "__main__":
    main()
