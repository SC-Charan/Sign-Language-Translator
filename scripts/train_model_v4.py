"""Train aspect-ratio-robust model_v4 and compare against model_v3 across aspect ratios."""

import hashlib
import json
import os
import pickle
import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from feature_extractor import extract_biomechanical_features
from scripts.load_external import STATIC_CLASSES, load_external_dataset
from train_model_v2 import SEED, TEST_SIZE, _augment_landmarks, _export_web_json

DATA_PATH = os.path.join(BASE_DIR, "data.pickle")
MODEL_V3_PATH = os.path.join(BASE_DIR, "model_v3.p")
MODEL_V4_PATH = os.path.join(BASE_DIR, "model_v4.p")
WEB_MODEL_PATH = os.path.join(BASE_DIR, "web", "model", "model.json")
METRICS_V4_PATH = os.path.join(BASE_DIR, "results", "metrics_v4.json")

TRAIN_RATIOS = [(1, 1), (4, 3), (3, 4), (16, 9), (9, 16)]
EVAL_RATIOS = [("1:1", (1, 1)), ("4:3", (640, 480)), ("16:9", (1280, 720)), ("9:16", (720, 1280))]


def _build_ar_train_features(lms_list, labels_list, rng):
    X, y = [], []
    for lms, label in zip(lms_list, labels_list):
        X.append(extract_biomechanical_features(lms, frame_w=1, frame_h=1, mirror=False)[0])
        y.append(label)
        X.append(extract_biomechanical_features(lms, frame_w=1, frame_h=1, mirror=True)[0])
        y.append(label)

        rw, rh = TRAIN_RATIOS[int(rng.integers(0, len(TRAIN_RATIOS)))]
        xs = [l.x for l in lms]
        ys = [l.y for l in lms]
        aug_lms = _augment_landmarks(xs, ys, rng)
        X.append(extract_biomechanical_features(aug_lms, frame_w=rw, frame_h=rh, mirror=False)[0])
        y.append(label)
    return np.array(X, dtype=np.float32), y


def _eval_at_ratio(model, lms_list, y_true, fw, fh):
    X = np.vstack([extract_biomechanical_features(lms, frame_w=fw, frame_h=fh, mirror=False) for lms in lms_list])
    y_pred = [str(p) for p in model.predict(X)]
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=STATIC_CLASSES, average="macro", zero_division=0))
    rep = classification_report(y_true, y_pred, labels=STATIC_CLASSES, output_dict=True, zero_division=0)
    weakest_cls, weakest_f1 = min(((c, float(rep[c]["f1-score"])) for c in STATIC_CLASSES), key=lambda kv: kv[1])
    return {
        "accuracy_pct": round(acc * 100, 2),
        "macro_f1_pct": round(macro_f1 * 100, 2),
        "weakest_class": weakest_cls,
        "weakest_f1": round(weakest_f1, 4),
    }


def main():
    with open(DATA_PATH, "rb") as f:
        d = pickle.load(f)
    raw_train, raw_test, y_train_raw, y_test_raw = train_test_split(
        d["data"], d["labels"], test_size=TEST_SIZE, random_state=SEED, stratify=d["labels"]
    )
    orig_tr_lms = [[SimpleNamespace(x=s[i], y=s[i + 1]) for i in range(0, 42, 2)] for s in raw_train]
    orig_te_lms = [[SimpleNamespace(x=s[i], y=s[i + 1]) for i in range(0, 42, 2)] for s in raw_test]

    ext_lms, ext_labels, _ = load_external_dataset()
    ext_tr_lms, ext_te_lms, ext_tr_y, ext_te_y = train_test_split(
        ext_lms, ext_labels, test_size=0.20, random_state=SEED, stratify=ext_labels
    )

    rng = np.random.default_rng(SEED)
    X_tr_orig, y_tr_orig = _build_ar_train_features(orig_tr_lms, y_train_raw, rng)
    X_tr_ext, y_tr_ext = _build_ar_train_features(ext_tr_lms, ext_tr_y, rng)
    X_train = np.vstack([X_tr_orig, X_tr_ext])
    y_train = y_tr_orig + y_tr_ext

    m_v4 = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=120,
            early_stopping=False,
            random_state=SEED,
        )),
    ])
    m_v4.fit(X_train, y_train)

    with open(MODEL_V4_PATH, "wb") as f:
        pickle.dump({"model": m_v4, "feature_dim": 70, "version": "biomechanical_v4_ar"}, f)
    with open(MODEL_V3_PATH, "rb") as f:
        m_v3 = pickle.load(f)["model"]

    tmp_json = WEB_MODEL_PATH + ".v4.tmp"
    v4_json_bytes = _export_web_json(m_v4, tmp_json)

    v3_table, v4_table = {}, {}
    for name, (fw, fh) in EVAL_RATIOS:
        v3_table[name] = {
            "orig": _eval_at_ratio(m_v3, orig_te_lms, y_test_raw, fw, fh),
            "ext": _eval_at_ratio(m_v3, ext_te_lms, ext_te_y, fw, fh),
        }
        v4_table[name] = {
            "orig": _eval_at_ratio(m_v4, orig_te_lms, y_test_raw, fw, fh),
            "ext": _eval_at_ratio(m_v4, ext_te_lms, ext_te_y, fw, fh),
        }

    v3_worst = min(min(v["orig"]["accuracy_pct"], v["ext"]["accuracy_pct"]) for v in v3_table.values())
    v4_worst = min(min(v["orig"]["accuracy_pct"], v["ext"]["accuracy_pct"]) for v in v4_table.values())
    v4_11_ok = (
        v4_table["1:1"]["orig"]["accuracy_pct"] >= v3_table["1:1"]["orig"]["accuracy_pct"] - 0.3
        and v4_table["1:1"]["ext"]["accuracy_pct"] >= v3_table["1:1"]["ext"]["accuracy_pct"] - 0.3
    )
    promoted = bool(v4_11_ok and (v4_worst > v3_worst))

    if promoted:
        os.replace(tmp_json, WEB_MODEL_PATH)
    elif os.path.exists(tmp_json):
        os.remove(tmp_json)

    with open(MODEL_V4_PATH, "rb") as f:
        v4_sha = hashlib.sha256(f.read()).hexdigest()

    metrics_v4 = {
        "date": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "feature_dim": 70,
        "classes": STATIC_CLASSES,
        "model_v4_sha256": v4_sha,
        "model_v4_bytes": os.path.getsize(MODEL_V4_PATH),
        "exported_json_bytes": v4_json_bytes,
        "promoted_to_web": promoted,
        "v3_worst_ratio_acc_pct": v3_worst,
        "v4_worst_ratio_acc_pct": v4_worst,
        "v3_by_ratio": v3_table,
        "v4_by_ratio": v4_table,
    }
    with open(METRICS_V4_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_v4, f, indent=2)

    print(f"v3 worst={v3_worst:.2f}% | v4 worst={v4_worst:.2f}% | v4_11_ok={v4_11_ok} | promoted={promoted} | json={v4_json_bytes/1024:.1f} KB")
    for name, _ in EVAL_RATIOS:
        print(
            f"  {name}: v3(orig={v3_table[name]['orig']['accuracy_pct']}%, ext={v3_table[name]['ext']['accuracy_pct']}%) | "
            f"v4(orig={v4_table[name]['orig']['accuracy_pct']}%, ext={v4_table[name]['ext']['accuracy_pct']}%)"
        )


if __name__ == "__main__":
    main()
