"""Train model_v3 on data.pickle + 80% external data, evaluate vs model_v2 on both held-out sets."""

import json
import os
import pickle
import sys
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from feature_extractor import extract_biomechanical_features
from scripts.load_external import STATIC_CLASSES, load_external_dataset
from train_model_v2 import SEED, TEST_SIZE, _augment_landmarks, _build_features, _export_web_json

DATA_PATH = os.path.join(BASE_DIR, "data.pickle")
MODEL_V2_PATH = os.path.join(BASE_DIR, "model_v2.p")
MODEL_V3_PATH = os.path.join(BASE_DIR, "model_v3.p")
WEB_MODEL_PATH = os.path.join(BASE_DIR, "web", "model", "model.json")
EXT_EVAL_PATH = os.path.join(BASE_DIR, "results", "external_eval.json")


def _build_ext_features(lms_list, labels_list, augment: bool, rng=None):
    X, y = [], []
    for lms, label in zip(lms_list, labels_list):
        X.append(extract_biomechanical_features(lms, frame_w=1, frame_h=1, mirror=False)[0])
        y.append(label)
        if augment:
            X.append(extract_biomechanical_features(lms, frame_w=1, frame_h=1, mirror=True)[0])
            y.append(label)
            xs = [l.x for l in lms]
            ys = [l.y for l in lms]
            aug_lms = _augment_landmarks(xs, ys, rng)
            X.append(extract_biomechanical_features(aug_lms, frame_w=1, frame_h=1, mirror=False)[0])
            y.append(label)
    return np.array(X, dtype=np.float32), y


def _score(model, X, y_true):
    y_pred = [str(p) for p in model.predict(X)]
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "accuracy_pct": round(float(accuracy_score(y_true, y_pred)) * 100, 2),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=STATIC_CLASSES, average="macro", zero_division=0)), 6),
        "macro_f1_pct": round(float(f1_score(y_true, y_pred, labels=STATIC_CLASSES, average="macro", zero_division=0)) * 100, 2),
    }


def main():
    with open(DATA_PATH, "rb") as f:
        d = pickle.load(f)
    raw_train, raw_test, y_train_raw, y_test_raw = train_test_split(
        d["data"], d["labels"], test_size=TEST_SIZE, random_state=SEED, stratify=d["labels"]
    )

    ext_lms, ext_labels, _ = load_external_dataset()
    ext_train_lms, ext_test_lms, ext_train_y, ext_test_y = train_test_split(
        ext_lms, ext_labels, test_size=0.20, random_state=SEED, stratify=ext_labels
    )

    rng = np.random.default_rng(SEED)
    X_orig_tr, y_orig_tr = _build_features(raw_train, y_train_raw, augment=True, rng=rng)
    X_orig_te, y_orig_te = _build_features(raw_test, y_test_raw, augment=False)
    X_ext_tr, y_ext_tr = _build_ext_features(ext_train_lms, ext_train_y, augment=True, rng=rng)
    X_ext_te, y_ext_te = _build_ext_features(ext_test_lms, ext_test_y, augment=False)

    X_comb_tr = np.vstack([X_orig_tr, X_ext_tr])
    y_comb_tr = y_orig_tr + y_ext_tr

    with open(MODEL_V2_PATH, "rb") as f:
        m_v2 = pickle.load(f)["model"]

    m_v3 = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=120,
            early_stopping=False,
            random_state=SEED,
        )),
    ])
    m_v3.fit(X_comb_tr, y_comb_tr)

    with open(MODEL_V3_PATH, "wb") as f:
        pickle.dump({"model": m_v3, "feature_dim": 70, "version": "biomechanical_v3_ext"}, f)

    v2_orig = _score(m_v2, X_orig_te, y_orig_te)
    v2_ext = _score(m_v2, X_ext_te, y_ext_te)
    v3_orig = _score(m_v3, X_orig_te, y_orig_te)
    v3_ext = _score(m_v3, X_ext_te, y_ext_te)

    promoted = (v3_ext["accuracy"] > v2_ext["accuracy"]) and (v3_orig["accuracy"] >= v2_orig["accuracy"])
    if promoted:
        _export_web_json(m_v3, WEB_MODEL_PATH)

    with open(EXT_EVAL_PATH, "r", encoding="utf-8") as f:
        ext_report = json.load(f)
    ext_report["model_v3_comparison"] = {
        "ext_train_samples_raw": len(ext_train_lms),
        "ext_test_samples": len(ext_test_lms),
        "orig_test_samples": len(X_orig_te),
        "model_v2": {"orig_held_out": v2_orig, "ext_held_out": v2_ext},
        "model_v3": {"orig_held_out": v3_orig, "ext_held_out": v3_ext},
        "promoted_to_web": promoted,
    }
    with open(EXT_EVAL_PATH, "w", encoding="utf-8") as f:
        json.dump(ext_report, f, indent=2)

    print("model_v2 -> orig:", v2_orig, "| ext20%:", v2_ext)
    print("model_v3 -> orig:", v3_orig, "| ext20%:", v3_ext)
    print("promoted_to_web:", promoted)


if __name__ == "__main__":
    main()
