import unittest
from types import SimpleNamespace

import numpy as np

from feature_extractor import extract_biomechanical_features


def _make_synthetic_hand():
    """Return 21 synthetic (x, y) landmarks with non-zero palm length."""
    coords = [
        (0.50, 0.80),  # 0: wrist
        (0.45, 0.75), (0.42, 0.68), (0.40, 0.62), (0.38, 0.56),  # thumb
        (0.46, 0.62), (0.46, 0.52), (0.46, 0.44), (0.46, 0.37),  # index
        (0.50, 0.60), (0.50, 0.49), (0.50, 0.40), (0.50, 0.33),  # middle
        (0.54, 0.62), (0.55, 0.52), (0.56, 0.44), (0.57, 0.38),  # ring
        (0.58, 0.65), (0.60, 0.57), (0.62, 0.51), (0.63, 0.46),  # pinky
    ]
    return [SimpleNamespace(x=x, y=y) for x, y in coords]


class TestFeatureExtractor(unittest.TestCase):
    def test_output_shape_and_dtype(self):
        hand = _make_synthetic_hand()
        feats = extract_biomechanical_features(hand, frame_w=640, frame_h=480)
        self.assertEqual(feats.shape, (1, 70))
        self.assertEqual(feats.dtype, np.float32)

    def test_translation_invariance(self):
        hand = _make_synthetic_hand()
        shifted = [SimpleNamespace(x=l.x + 0.25, y=l.y - 0.15) for l in hand]
        f1 = extract_biomechanical_features(hand, frame_w=640, frame_h=480)
        f2 = extract_biomechanical_features(shifted, frame_w=640, frame_h=480)
        np.testing.assert_allclose(f1, f2, atol=5e-4)

    def test_uniform_scale_invariance(self):
        hand = _make_synthetic_hand()
        scaled = [SimpleNamespace(x=l.x * 2.3, y=l.y * 2.3) for l in hand]
        f1 = extract_biomechanical_features(hand, frame_w=640, frame_h=480)
        f2 = extract_biomechanical_features(scaled, frame_w=640, frame_h=480)
        np.testing.assert_allclose(f1, f2, atol=5e-4)

    def test_mirror_flips_x_coords_and_preserves_invariants(self):
        hand = _make_synthetic_hand()
        orig = extract_biomechanical_features(hand, frame_w=640, frame_h=480, mirror=False)[0]
        mirr = extract_biomechanical_features(hand, frame_w=640, frame_h=480, mirror=True)[0]
        # Relative x coords (even indices in 0..39) are negated; y coords & distances/angles match
        np.testing.assert_allclose(mirr[0:40:2], -orig[0:40:2], atol=1e-5)
        np.testing.assert_allclose(mirr[1:40:2], orig[1:40:2], atol=1e-5)
        np.testing.assert_allclose(mirr[40:70], orig[40:70], atol=1e-5)

    def test_opencv_shape_unpacking_order_640x480(self):
        # OpenCV frame.shape[:2] is (height, width) = (480, 640)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        h, w = frame.shape[:2]
        self.assertEqual((w, h), (640, 480))
        hand = _make_synthetic_hand()
        f_correct = extract_biomechanical_features(hand, frame_w=w, frame_h=h)
        f_swapped = extract_biomechanical_features(hand, frame_w=h, frame_h=w)
        # Swapping w and h distorts x/y aspect ratio and changes the feature vector
        self.assertGreater(float(np.max(np.abs(f_correct - f_swapped))), 0.1)


if __name__ == "__main__":
    unittest.main()
