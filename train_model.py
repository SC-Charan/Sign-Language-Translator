"""
Vision Pro — Biomechanical Model Training Pipeline
Trains an ExtraTreesClassifier on 70 biomechanical hand landmark features.
Splits raw samples into train and held-out test sets BEFORE mirror augmentation
to prevent train/test data leakage.
"""

import argparse
import json
import os
import pickle
from datetime import datetime, timezone

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from feature_extractor import extract_biomechanical_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data.pickle")
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "model.p")
METRICS_PATH = os.path.join(BASE_DIR, "results", "metrics.json")

SEED = 42
TEST_SIZE = 0.15


class MockLandmark:
    def __init__(self, x, y):
        self.x = x
        self.y = y


def _extract_features(raw_samples, raw_labels, augment_mirror: bool):
    """Extract 70-dim biomechanical features, optionally adding mirrored copies."""
    X = []
    y = []
    for sample, label in zip(raw_samples, raw_labels):
        xs = sample[0:42:2]
        ys = sample[1:42:2]
        landmarks = [MockLandmark(xs[i], ys[i]) for i in range(21)]

        X.append(extract_biomechanical_features(landmarks, frame_w=1, frame_h=1, mirror=False)[0])
        y.append(label)

        if augment_mirror:
            X.append(extract_biomechanical_features(landmarks, frame_w=1, frame_h=1, mirror=True)[0])
            y.append(label)

    return np.array(X, dtype=np.float32), y


def _compute_leaky_accuracy(raw_data, raw_labels) -> float:
    """Reproduce the legacy post-augmentation split for comparison only."""
    X_all, y_all = _extract_features(raw_data, raw_labels, augment_mirror=True)
    x_tr, x_te, y_tr, y_te = train_test_split(
        X_all, y_all, test_size=TEST_SIZE, random_state=SEED, stratify=y_all
    )
    clf = ExtraTreesClassifier(n_estimators=120, random_state=SEED, n_jobs=-1)
    clf.fit(x_tr, y_tr)
    return float(accuracy_score(y_te, clf.predict(x_te)))


def main():
    parser = argparse.ArgumentParser(description="Train ExtraTrees ASL classifier without mirror leakage.")
    parser.add_argument("--out", default=DEFAULT_MODEL_PATH, help="Output model path (default: model.p)")
    parser.add_argument("--compare-leaky", action="store_true", help="Also compute legacy leaky split accuracy")
    args = parser.parse_args()

    model_path = args.out if os.path.isabs(args.out) else os.path.join(BASE_DIR, args.out)

    print("=" * 65)
    print("  Vision Pro — Leak-Free Biomechanical Training Pipeline")
    print("=" * 65)

    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found.")
        return

    with open(DATA_PATH, "rb") as f:
        data_dict = pickle.load(f)

    raw_data = data_dict["data"]
    raw_labels = data_dict["labels"]

    # Split raw samples BEFORE mirror augmentation so no sample or its mirror
    # can appear in both train and test.
    raw_train, raw_test, y_train_raw, y_test_raw = train_test_split(
        raw_data, raw_labels, test_size=TEST_SIZE, random_state=SEED, stratify=raw_labels
    )

    print(f"Raw split: {len(raw_train)} train, {len(raw_test)} held-out test (seed={SEED}).")
    X_train, y_train = _extract_features(raw_train, y_train_raw, augment_mirror=True)
    X_test, y_test = _extract_features(raw_test, y_test_raw, augment_mirror=False)
    print(f"Train (with mirror augmentation): {len(X_train)} samples | Test (unaugmented): {len(X_test)} samples.")

    print("Fitting ExtraTreesClassifier (120 trees)...")
    clf = ExtraTreesClassifier(n_estimators=120, random_state=SEED, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    report_dict = classification_report(y_test, y_pred, output_dict=True)

    print(f"\n--> Held-Out Test Accuracy: {accuracy * 100:.2f}%")
    print(f"--> Held-Out Macro F1:      {macro_f1 * 100:.2f}%\n")
    print(classification_report(y_test, y_pred))

    per_class = {
        label: {
            "precision": round(float(vals["precision"]), 6),
            "recall": round(float(vals["recall"]), 6),
            "f1_score": round(float(vals["f1-score"]), 6),
            "support": int(vals["support"]),
        }
        for label, vals in report_dict.items()
        if label not in ("accuracy", "macro avg", "weighted avg")
    }

    metrics = {
        "date": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "test_size": TEST_SIZE,
        "group_split_possible": False,
        "group_split_note": "data.pickle contains only 'data' and 'labels' keys (no person/session/file IDs).",
        "raw_samples_total": len(raw_data),
        "raw_train_samples": len(raw_train),
        "augmented_train_samples": len(X_train),
        "held_out_test_samples": len(X_test),
        "overall_accuracy": round(accuracy, 6),
        "overall_accuracy_pct": round(accuracy * 100, 2),
        "macro_f1": round(macro_f1, 6),
        "macro_f1_pct": round(macro_f1 * 100, 2),
        "per_class": per_class,
    }

    if args.compare_leaky:
        leaky_acc = _compute_leaky_accuracy(raw_data, raw_labels)
        metrics["legacy_leaky_accuracy"] = round(leaky_acc, 6)
        metrics["legacy_leaky_accuracy_pct"] = round(leaky_acc * 100, 2)
        print(f"--> Legacy Leaky Split Accuracy (for comparison): {leaky_acc * 100:.2f}%")

    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved evaluation metrics to: {METRICS_PATH}")

    with open(model_path, "wb") as f:
        pickle.dump({"model": clf, "feature_dim": 70, "version": "biomechanical_v2"}, f)
    print(f"Saved model to: {model_path}")


if __name__ == "__main__":
    main()
