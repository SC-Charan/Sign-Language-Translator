import json
import os
import pickle
import random
import unittest

import numpy as np

from feature_extractor import extract_biomechanical_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data.pickle")
MODEL_V2_PATH = os.path.join(BASE_DIR, "model_v2.p")
WEB_MODEL_PATH = os.path.join(BASE_DIR, "web", "model", "model.json")


class _MockLandmark:
    def __init__(self, x, y):
        self.x = x
        self.y = y


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def forward_json_model(spec: dict, X: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Reference forward pass matching web/js/classifier.js."""
    mean = np.asarray(spec["scaler"]["mean"], dtype=np.float64)
    scale = np.asarray(spec["scaler"]["scale"], dtype=np.float64)
    h = (np.asarray(X, dtype=np.float64) - mean) / scale

    for layer in spec["layers"]:
        w = np.asarray(layer["weights"], dtype=np.float64)
        b = np.asarray(layer["bias"], dtype=np.float64)
        h = h @ w + b
        act = layer["activation"]
        if act == "relu":
            h = np.maximum(0.0, h)
        elif act == "softmax":
            h = _softmax(h)
        elif act != "identity":
            raise ValueError(f"Unsupported activation: {act}")

    classes = spec["classes"]
    preds = [classes[int(i)] for i in np.argmax(h, axis=1)]
    return preds, h


class TestModelExport(unittest.TestCase):
    def test_web_json_matches_sklearn_model_v2_on_500_samples(self):
        with open(WEB_MODEL_PATH, "r", encoding="utf-8") as f:
            spec = json.load(f)
        with open(MODEL_V2_PATH, "rb") as f:
            sk_model = pickle.load(f)["model"]
        with open(DATA_PATH, "rb") as f:
            raw_data = pickle.load(f)["data"]

        rng = random.Random(42)
        samples = rng.sample(raw_data, 500)
        X = np.vstack([
            extract_biomechanical_features(
                [_MockLandmark(s[i], s[i + 1]) for i in range(0, 42, 2)],
                frame_w=1,
                frame_h=1,
                mirror=False,
            )
            for s in samples
        ])

        sk_probs = sk_model.predict_proba(X)
        sk_preds = [str(c) for c in sk_model.predict(X)]

        json_preds, json_probs = forward_json_model(spec, X)

        self.assertEqual(json_preds, sk_preds)
        max_diff = float(np.max(np.abs(json_probs - sk_probs)))
        self.assertLess(max_diff, 1e-4)


if __name__ == "__main__":
    unittest.main()
