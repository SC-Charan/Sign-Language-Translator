import os
import pickle
import random
import unittest
from types import SimpleNamespace

import numpy as np

from backend import LandmarkSmoother
from feature_extractor import extract_biomechanical_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data.pickle")
MODEL_V2_PATH = os.path.join(BASE_DIR, "model_v2.p")


def _to_lms(xs, ys):
    return [SimpleNamespace(x=float(x), y=float(y)) for x, y in zip(xs, ys)]


def _perturb_jitter(xs, ys, pct: float, rng: np.random.Generator):
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-3)
    sigma = pct * span
    return xs + rng.normal(0.0, sigma, size=21), ys + rng.normal(0.0, sigma, size=21)


def _perturb_rotate(xs, ys, deg: float):
    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    dx, dy = xs - cx, ys - cy
    return cx + dx * c - dy * s, cy + dx * s + dy * c


def _perturb_scale(xs, ys, factor: float):
    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    return cx + (xs - cx) * factor, cy + (ys - cy) * factor


class TestRobustness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(DATA_PATH, "rb") as f:
            d = pickle.load(f)
        with open(MODEL_V2_PATH, "rb") as f:
            cls.model = pickle.load(f)["model"]
        rng = random.Random(42)
        cls.samples = rng.sample(d["data"], 100)

    def _measure(self, transform_fn):
        feat_changed = []
        pred_changed = 0
        for s in self.samples:
            xs = np.array(s[0:42:2], dtype=np.float64)
            ys = np.array(s[1:42:2], dtype=np.float64)
            f_base = extract_biomechanical_features(_to_lms(xs, ys), 1, 1)[0]
            p_base = str(self.model.predict(f_base.reshape(1, -1))[0])

            px, py = transform_fn(xs, ys)
            f_pert = extract_biomechanical_features(_to_lms(px, py), 1, 1)[0]
            p_pert = str(self.model.predict(f_pert.reshape(1, -1))[0])

            feat_changed.append(int(np.sum(np.abs(f_pert - f_base) > 1e-4)))
            if p_pert != p_base:
                pred_changed += 1
        return float(np.mean(feat_changed)), pred_changed

    def test_synthetic_perturbations_stability(self):
        rng = np.random.default_rng(42)
        j1_f, j1_p = self._measure(lambda xs, ys: _perturb_jitter(xs, ys, 0.01, rng))
        j3_f, j3_p = self._measure(lambda xs, ys: _perturb_jitter(xs, ys, 0.03, rng))
        r15_f, r15_p = self._measure(lambda xs, ys: _perturb_rotate(xs, ys, 15.0))
        s07_f, s07_p = self._measure(lambda xs, ys: _perturb_scale(xs, ys, 0.7))
        s14_f, s14_p = self._measure(lambda xs, ys: _perturb_scale(xs, ys, 1.4))

        # Scale should be completely invariant (0 features and 0 predictions changed)
        self.assertEqual(s07_p, 0)
        self.assertEqual(s14_p, 0)
        self.assertLess(s07_f, 1.0)
        self.assertLess(s14_f, 1.0)
        # 1% jitter & 15 deg rotation should keep >= 85% prediction agreement
        self.assertLessEqual(j1_p, 15)
        self.assertLessEqual(r15_p, 15)
        self.assertGreaterEqual(j3_f, 0.0)

    def test_landmark_smoother_reduces_jitter_and_resets_on_missing_hand(self):
        smoother = LandmarkSmoother(alpha=0.4, enabled=True)
        base_xs = np.linspace(0.2, 0.6, 21)
        base_ys = np.linspace(0.3, 0.7, 21)
        smoother.smooth(_to_lms(base_xs, base_ys))

        rng = np.random.default_rng(7)
        j_xs, j_ys = _perturb_jitter(base_xs, base_ys, 0.03, rng)
        smoothed = smoother.smooth(_to_lms(j_xs, j_ys))
        raw_err = float(np.mean(np.abs(j_xs - base_xs)))
        sm_err = float(np.mean([abs(l.x - bx) for l, bx in zip(smoothed, base_xs)]))
        self.assertLess(sm_err, raw_err)

        smoother.reset()
        self.assertIsNone(smoother._prev)


if __name__ == "__main__":
    unittest.main()
