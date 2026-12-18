"""Load external ASLNow! JSON landmark dataset and map to the 24 static ASL classes."""

import json
import os
from types import SimpleNamespace

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_EXTERNAL_DIR = os.path.join(BASE_DIR, "external_data", "asl-now-fingerspelling")
STATIC_CLASSES = sorted(set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") - {"J", "Z"})


def load_external_dataset(external_dir: str = DEFAULT_EXTERNAL_DIR):
    """
    Load 21-landmark JSON files from external_dir/<CLASS>/*.json.
    Returns (samples, labels, stats) where samples is a list of 21-landmark lists.
    """
    if not os.path.isdir(external_dir):
        raise FileNotFoundError(f"External dataset directory not found: {external_dir}")

    all_dirs = sorted(
        d for d in os.listdir(external_dir)
        if os.path.isdir(os.path.join(external_dir, d)) and not d.startswith(".")
    )

    samples = []
    labels = []
    per_class_raw = {}
    per_class_kept = {}
    dropped = {}
    invalid_files = 0

    for cls in all_dirs:
        cls_dir = os.path.join(external_dir, cls)
        json_files = sorted(f for f in os.listdir(cls_dir) if f.endswith(".json"))
        per_class_raw[cls] = len(json_files)

        if cls not in STATIC_CLASSES:
            dropped[cls] = len(json_files)
            continue

        kept = 0
        for fname in json_files:
            fpath = os.path.join(cls_dir, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if (
                not isinstance(data, list)
                or len(data) != 21
                or not all(isinstance(pt, dict) and {"x", "y", "z"}.issubset(pt.keys()) for pt in data)
            ):
                invalid_files += 1
                continue
            lms = [SimpleNamespace(x=float(pt["x"]), y=float(pt["y"]), z=float(pt["z"])) for pt in data]
            samples.append(lms)
            labels.append(cls)
            kept += 1
        per_class_kept[cls] = kept

    stats = {
        "total_dirs": len(all_dirs),
        "all_classes": all_dirs,
        "kept_classes": sorted(per_class_kept.keys()),
        "dropped_classes": dropped,
        "per_class_raw": per_class_raw,
        "per_class_kept": per_class_kept,
        "total_raw_files": sum(per_class_raw.values()),
        "total_kept_samples": len(samples),
        "invalid_files": invalid_files,
        "aspect_ratio_note": "Normalized (x, y) with no resolution metadata; assumed 1:1 (approximation).",
    }
    return samples, labels, stats


def main():
    _, _, stats = load_external_dataset()
    print(f"All classes ({stats['total_dirs']}): {stats['all_classes']}")
    print(f"Total raw JSON files: {stats['total_raw_files']}")
    print(f"Dropped classes (dynamic J/Z): {stats['dropped_classes']}")
    print(f"Kept 24-class samples: {stats['total_kept_samples']} (invalid={stats['invalid_files']})")
    print(f"Per-class counts: {stats['per_class_kept']}")


if __name__ == "__main__":
    main()
