"""Train compact candidate models with jitter+rotation training augmentation and export the best <5 MB model for web."""

import hashlib
import json
import os
import pickle
from datetime import datetime, timezone

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from feature_extractor import extract_biomechanical_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data.pickle")
MODEL_V2_PATH = os.path.join(BASE_DIR, "model_v2.p")
WEB_MODEL_PATH = os.path.join(BASE_DIR, "web", "model", "model.json")
METRICS_V2_PATH = os.path.join(BASE_DIR, "results", "metrics_v2.json")

SEED = 42
TEST_SIZE = 0.15


class _MockLandmark:
    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)


def _augment_landmarks(xs, ys, rng):
    """Apply small Gaussian jitter (1.5% of hand span) and small rotation (+/-10 deg) in 2D."""
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-3)
    sigma = 0.015 * span
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    theta = float(rng.uniform(-np.deg2rad(10.0), np.deg2rad(10.0)))
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    out = []
    for x, y in zip(xs, ys):
        dx = x - cx
        dy = y - cy
        rx = cx + dx * cos_t - dy * sin_t + float(rng.normal(0.0, sigma))
        ry = cy + dx * sin_t + dy * cos_t + float(rng.normal(0.0, sigma))
        out.append(_MockLandmark(rx, ry))
    return out


def _build_features(raw_samples, raw_labels, augment: bool, rng=None):
    X, y = [], []
    for sample, label in zip(raw_samples, raw_labels):
        xs = sample[0:42:2]
        ys = sample[1:42:2]
        lms = [_MockLandmark(xs[i], ys[i]) for i in range(21)]
        X.append(extract_biomechanical_features(lms, frame_w=1, frame_h=1, mirror=False)[0])
        y.append(label)
        if augment:
            X.append(extract_biomechanical_features(lms, frame_w=1, frame_h=1, mirror=True)[0])
            y.append(label)
            aug_lms = _augment_landmarks(xs, ys, rng)
            X.append(extract_biomechanical_features(aug_lms, frame_w=1, frame_h=1, mirror=False)[0])
            y.append(label)
    return np.array(X, dtype=np.float32), y


def _export_web_json(pipe: Pipeline, out_path: str):
    """Export StandardScaler + MLPClassifier/LogisticRegression weights to JSON for plain-JS inference."""
    scaler: StandardScaler = pipe.named_steps["scaler"]
    clf = pipe.named_steps["clf"]

    if isinstance(clf, MLPClassifier):
        layers = []
        for idx, (w, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
            is_last = idx == len(clf.coefs_) - 1
            act = "softmax" if is_last else clf.activation
            layers.append({
                "weights": np.asarray(w, dtype=np.float64).tolist(),
                "bias": np.asarray(b, dtype=np.float64).tolist(),
                "activation": act,
            })
        model_type = "mlp"
    elif isinstance(clf, LogisticRegression):
        layers = [{
            "weights": np.asarray(clf.coef_.T, dtype=np.float64).tolist(),
            "bias": np.asarray(clf.intercept_, dtype=np.float64).tolist(),
            "activation": "softmax",
        }]
        model_type = "logistic"
    else:
        raise TypeError(f"Unsupported classifier for JSON export: {type(clf)}")

    payload = {
        "format": "biomechanical_mlp_json_v1",
        "model_type": model_type,
        "feature_dim": int(scaler.mean_.shape[0]),
        "classes": [str(c) for c in clf.classes_],
        "scaler": {
            "mean": np.asarray(scaler.mean_, dtype=np.float64).tolist(),
            "scale": np.asarray(scaler.scale_, dtype=np.float64).tolist(),
        },
        "layers": layers,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return os.path.getsize(out_path)


def _eval_model(clf, X_test, y_test, labels):
    y_pred = clf.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    rep = classification_report(y_test, y_pred, output_dict=True)
    weakest = min(
        ((lbl, float(rep[lbl]["f1-score"])) for lbl in labels),
        key=lambda kv: kv[1],
    )
    return acc, macro_f1, weakest


def main():
    with open(DATA_PATH, "rb") as f:
        data_dict = pickle.load(f)

    raw_data = data_dict["data"]
    raw_labels = data_dict["labels"]
    labels = sorted(set(raw_labels))

    raw_train, raw_test, y_train_raw, y_test_raw = train_test_split(
        raw_data, raw_labels, test_size=TEST_SIZE, random_state=SEED, stratify=raw_labels
    )

    rng = np.random.default_rng(SEED)
    X_train, y_train = _build_features(raw_train, y_train_raw, augment=True, rng=rng)
    X_test, y_test = _build_features(raw_test, y_test_raw, augment=False)
    print(f"Train samples: {len(X_train)} | Held-out test samples: {len(X_test)}")

    candidates = []

    # (a) Baseline ExtraTrees (not browser-exportable <5 MB)
    et = ExtraTreesClassifier(n_estimators=120, random_state=SEED, n_jobs=-1)
    et.fit(X_train, y_train)
    et_acc, et_f1, et_weak = _eval_model(et, X_test, y_test, labels)
    et_bytes = len(pickle.dumps(et))
    candidates.append({
        "name": "ExtraTreesClassifier(120)",
        "model": et,
        "accuracy": et_acc,
        "macro_f1": et_f1,
        "weakest_class": et_weak[0],
        "weakest_f1": et_weak[1],
        "export_bytes": et_bytes,
        "web_exportable": False,
    })

    # (b) Small MLP (128, 64)
    mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=120,
            early_stopping=False,
            random_state=SEED,
        )),
    ])
    mlp.fit(X_train, y_train)
    mlp_acc, mlp_f1, mlp_weak = _eval_model(mlp, X_test, y_test, labels)
    mlp_tmp = WEB_MODEL_PATH + ".mlp.tmp"
    mlp_bytes = _export_web_json(mlp, mlp_tmp)
    candidates.append({
        "name": "MLPClassifier(128,64)+StandardScaler",
        "model": mlp,
        "accuracy": mlp_acc,
        "macro_f1": mlp_f1,
        "weakest_class": mlp_weak[0],
        "weakest_f1": mlp_weak[1],
        "export_bytes": mlp_bytes,
        "web_exportable": mlp_bytes < 5 * 1024 * 1024,
        "tmp_json": mlp_tmp,
    })

    # (c) LogisticRegression
    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, random_state=SEED)),
    ])
    logreg.fit(X_train, y_train)
    lr_acc, lr_f1, lr_weak = _eval_model(logreg, X_test, y_test, labels)
    lr_tmp = WEB_MODEL_PATH + ".lr.tmp"
    lr_bytes = _export_web_json(logreg, lr_tmp)
    candidates.append({
        "name": "LogisticRegression+StandardScaler",
        "model": logreg,
        "accuracy": lr_acc,
        "macro_f1": lr_f1,
        "weakest_class": lr_weak[0],
        "weakest_f1": lr_weak[1],
        "export_bytes": lr_bytes,
        "web_exportable": lr_bytes < 5 * 1024 * 1024,
        "tmp_json": lr_tmp,
    })

    eligible = [c for c in candidates if c["web_exportable"]]
    winner = max(eligible, key=lambda c: c["macro_f1"])

    os.makedirs(os.path.dirname(WEB_MODEL_PATH), exist_ok=True)
    os.replace(winner["tmp_json"], WEB_MODEL_PATH)
    for c in candidates:
        tmp = c.get("tmp_json")
        if tmp and os.path.exists(tmp):
            os.remove(tmp)

    with open(MODEL_V2_PATH, "wb") as f:
        pickle.dump({"model": winner["model"], "feature_dim": 70, "version": "biomechanical_v2_compact"}, f)

    with open(MODEL_V2_PATH, "rb") as f:
        v2_sha256 = hashlib.sha256(f.read()).hexdigest()
    with open(WEB_MODEL_PATH, "rb") as f:
        web_sha256 = hashlib.sha256(f.read()).hexdigest()

    metrics_v2 = {
        "date": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "test_size": TEST_SIZE,
        "feature_dim": 70,
        "classes": labels,
        "winner": winner["name"],
        "model_v2_sha256": v2_sha256,
        "model_v2_bytes": os.path.getsize(MODEL_V2_PATH),
        "web_model_sha256": web_sha256,
        "web_model_bytes": os.path.getsize(WEB_MODEL_PATH),
        "candidates": [
            {
                "name": c["name"],
                "accuracy": round(c["accuracy"], 6),
                "accuracy_pct": round(c["accuracy"] * 100, 2),
                "macro_f1": round(c["macro_f1"], 6),
                "macro_f1_pct": round(c["macro_f1"] * 100, 2),
                "weakest_class": c["weakest_class"],
                "weakest_f1": round(c["weakest_f1"], 6),
                "export_bytes": c["export_bytes"],
                "web_exportable": c["web_exportable"],
            }
            for c in candidates
        ],
    }

    with open(METRICS_V2_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_v2, f, indent=2)

    for c in candidates:
        print(
            f"{c['name']}: acc={c['accuracy']*100:.2f}% macro_f1={c['macro_f1']*100:.2f}% "
            f"weakest={c['weakest_class']}({c['weakest_f1']:.4f}) size={c['export_bytes']/1024:.1f} KB "
            f"eligible={c['web_exportable']}"
        )
    print(f"Winner: {winner['name']} -> {MODEL_V2_PATH} & {WEB_MODEL_PATH}")


if __name__ == "__main__":
    main()
