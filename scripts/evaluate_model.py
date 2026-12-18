"""Evaluate model.p on data.pickle using the leak-free held-out split and save report + confusion matrix."""

import json
import os
import pickle
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

import sys
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from feature_extractor import extract_biomechanical_features

DATA_PATH = os.path.join(BASE_DIR, "data.pickle")
MODEL_PATH = os.path.join(BASE_DIR, "model.p")
REPORT_PATH = os.path.join(BASE_DIR, "results", "eval_report.json")
CM_PATH = os.path.join(BASE_DIR, "results", "confusion_matrix.png")

SEED = 42
TEST_SIZE = 0.15


class _MockLandmark:
    def __init__(self, x, y):
        self.x = x
        self.y = y


def main():
    with open(DATA_PATH, "rb") as f:
        data_dict = pickle.load(f)
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)["model"]

    raw_data = data_dict["data"]
    raw_labels = data_dict["labels"]

    # data.pickle contains only ['data', 'labels'] with no session/person/file metadata,
    # so a grouped split is not possible; use the same stratified held-out split as train_model.py.
    _, raw_test, _, y_test = train_test_split(
        raw_data, raw_labels, test_size=TEST_SIZE, random_state=SEED, stratify=raw_labels
    )

    X_test = np.array(
        [
            extract_biomechanical_features(
                [_MockLandmark(s[i], s[i + 1]) for i in range(0, 42, 2)],
                frame_w=1,
                frame_h=1,
                mirror=False,
            )[0]
            for s in raw_test
        ],
        dtype=np.float32,
    )

    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    report_dict = classification_report(y_test, y_pred, output_dict=True)

    labels = sorted(set(raw_labels))
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    confused_pairs = []
    for i, true_lbl in enumerate(labels):
        for j, pred_lbl in enumerate(labels):
            if i != j and cm[i, j] > 0:
                confused_pairs.append({
                    "true": true_lbl,
                    "predicted": pred_lbl,
                    "count": int(cm[i, j]),
                })
    confused_pairs.sort(key=lambda x: (-x["count"], x["true"], x["predicted"]))
    top10_confused = confused_pairs[:10]

    per_class = {
        lbl: {
            "precision": round(float(report_dict[lbl]["precision"]), 6),
            "recall": round(float(report_dict[lbl]["recall"]), 6),
            "f1_score": round(float(report_dict[lbl]["f1-score"]), 6),
            "support": int(report_dict[lbl]["support"]),
        }
        for lbl in labels
    }

    weakest5 = sorted(per_class.items(), key=lambda kv: kv[1]["f1_score"])[:5]

    payload = {
        "date": datetime.now(timezone.utc).isoformat(),
        "split_type": "stratified_random_held_out",
        "group_split_possible": False,
        "caveat": (
            "data.pickle has only ['data', 'labels'] (no person/session/file IDs), "
            "so a grouped split is impossible; 98.81% may be optimistic due to near-duplicate consecutive frames."
        ),
        "seed": SEED,
        "test_size": TEST_SIZE,
        "test_samples": len(X_test),
        "overall_accuracy": round(acc, 6),
        "overall_accuracy_pct": round(acc * 100, 2),
        "macro_f1": round(macro_f1, 6),
        "macro_f1_pct": round(macro_f1 * 100, 2),
        "per_class": per_class,
        "weakest_5_classes": [{"class": k, **v} for k, v in weakest5],
        "top_10_confused_pairs": top10_confused,
    }

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    fig, ax = plt.subplots(figsize=(10, 8), dpi=120)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"ASL Held-Out Confusion Matrix (Acc: {acc*100:.2f}%, Macro F1: {macro_f1*100:.2f}%)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(CM_PATH)
    plt.close(fig)

    print(f"Accuracy: {acc*100:.2f}% | Macro F1: {macro_f1*100:.2f}%")
    print("Weakest 5 classes:", [(k, v["f1_score"]) for k, v in weakest5])
    print("Top 10 confused pairs:", top10_confused)


if __name__ == "__main__":
    main()
