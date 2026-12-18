"""Cross-dataset evaluation of model.p and model_v2.p on the external ASLNow! dataset."""

import json
import os
import pickle
import sys
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from feature_extractor import extract_biomechanical_features
from scripts.load_external import STATIC_CLASSES, load_external_dataset

OUTPUT_PATH = os.path.join(BASE_DIR, "results", "external_eval.json")


def evaluate_model_on_features(model, X, y_true, labels):
    y_pred = [str(p) for p in model.predict(X)]
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    per_class_f1 = {lbl: round(float(rep[lbl]["f1-score"]), 6) for lbl in labels}

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    confused = []
    for i, t_lbl in enumerate(labels):
        for j, p_lbl in enumerate(labels):
            if i != j and cm[i, j] > 0:
                confused.append({"true": t_lbl, "predicted": p_lbl, "count": int(cm[i, j])})
    confused.sort(key=lambda x: (-x["count"], x["true"], x["predicted"]))

    return {
        "accuracy": round(acc, 6),
        "accuracy_pct": round(acc * 100, 2),
        "macro_f1": round(macro_f1, 6),
        "macro_f1_pct": round(macro_f1 * 100, 2),
        "per_class_f1": per_class_f1,
        "top_10_confused": confused[:10],
    }


def main():
    samples, y_ext, stats = load_external_dataset()
    X_orig = np.vstack([
        extract_biomechanical_features(lms, frame_w=1, frame_h=1, mirror=False)
        for lms in samples
    ])
    X_mirr = np.vstack([
        extract_biomechanical_features(lms, frame_w=1, frame_h=1, mirror=True)
        for lms in samples
    ])

    with open(os.path.join(BASE_DIR, "model.p"), "rb") as f:
        m_v1 = pickle.load(f)["model"]
    with open(os.path.join(BASE_DIR, "model_v2.p"), "rb") as f:
        m_v2 = pickle.load(f)["model"]

    res = {
        "date": datetime.now(timezone.utc).isoformat(),
        "dataset": "sid220/asl-now-fingerspelling",
        "license": "MIT",
        "stats": stats,
        "models": {
            "model.p": {
                "unmirrored": evaluate_model_on_features(m_v1, X_orig, y_ext, STATIC_CLASSES),
                "mirrored": evaluate_model_on_features(m_v1, X_mirr, y_ext, STATIC_CLASSES),
            },
            "model_v2.p": {
                "unmirrored": evaluate_model_on_features(m_v2, X_orig, y_ext, STATIC_CLASSES),
                "mirrored": evaluate_model_on_features(m_v2, X_mirr, y_ext, STATIC_CLASSES),
            },
        },
    }

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    for name, block in res["models"].items():
        u = block["unmirrored"]
        m = block["mirrored"]
        print(
            f"{name}: unmirrored acc={u['accuracy_pct']:.2f}% f1={u['macro_f1_pct']:.2f}% | "
            f"mirrored acc={m['accuracy_pct']:.2f}% f1={m['macro_f1_pct']:.2f}%"
        )
        print(f"  top confusions (unmirrored): {u['top_10_confused'][:5]}")


if __name__ == "__main__":
    main()
