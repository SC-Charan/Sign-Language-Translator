"""
backend.py — Core AI Engine, Pose Renderer, TTS & Session State
Separates ML inference, debouncing, and media rendering from the UI layer.
"""

import os
import sys
import json
import time
import pickle
import logging
import threading
import subprocess
from collections import deque, Counter

logger = logging.getLogger(__name__)

import cv2
import numpy as np
import mediapipe as mp
from PIL import Image

from feature_extractor import extract_biomechanical_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ASL_HINTS = {
    "A": "Fist · thumb rests on side",
    "B": "4 fingers upright · thumb folded in",
    "C": "Curved C shape (thumb & fingers)",
    "D": "Index up · others curve to thumb",
    "E": "Fingers bent · thumb tucked under",
    "F": "Index & thumb circle · others up",
    "G": "Index points sideways · thumb parallel",
    "H": "Index & middle point sideways",
    "I": "Pinky finger only upright",
    "K": "Index & middle up · thumb between",
    "L": "L-shape: index up · thumb out",
    "M": "3 fingers over thumb",
    "N": "2 fingers over thumb",
    "O": "Fingers & thumb form an O",
    "P": "K shape pointed down",
    "Q": "G shape pointed down",
    "R": "Index & middle crossed",
    "S": "Fist · thumb over fingers",
    "T": "Thumb between index & middle",
    "U": "Index & middle up together",
    "V": "Peace sign: index & middle apart",
    "W": "Index, middle & ring up apart",
    "X": "Index hooked / crooked",
    "Y": "Thumb & pinky out · 'hang loose'",
}

PRACTICE_WORDS = [
    "HELLO", "SIGN", "KMEC", "LOVE", "HELP",
    "GOOD", "NAME", "PEACE", "WORLD", "THANK",
]

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
]

FINGER_COLORS_BGR = [
    ((0, 165, 255), (0, 4)),    # Thumb: Orange
    ((255, 212, 0), (5, 8)),    # Index: Cyan
    ((128, 255, 0), (9, 12)),   # Middle: Green
    ((255, 120, 80), (13, 16)), # Ring: Sky Blue
    ((255, 80, 200), (17, 20)), # Pinky: Magenta
]


def load_asl_poses() -> dict:
    path = os.path.join(BASE_DIR, "asl_poses.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load asl_poses.json: %s", exc)
        return {}


def render_pose_image(pts, size: int = 160, bg_bgr=(11, 16, 25)) -> Image.Image:
    """Renders a crisp anti-aliased 21-landmark hand skeleton diagram as a PIL Image."""
    canvas = np.full((size, size, 3), bg_bgr, dtype=np.uint8)
    if not pts:
        return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

    px = [(int(x * size), int(y * size)) for x, y in pts]

    # Palm base lines
    for s, e in [(0, 5), (5, 9), (9, 13), (13, 17), (0, 17)]:
        cv2.line(canvas, px[s], px[e], (70, 90, 120), 2, cv2.LINE_AA)

    # Finger bones colored by finger
    bone_map = {
        (0,1): (0,165,255), (1,2): (0,165,255), (2,3): (0,165,255), (3,4): (0,165,255),
        (5,6): (255,212,0), (6,7): (255,212,0), (7,8): (255,212,0),
        (9,10): (128,255,0), (10,11): (128,255,0), (11,12): (128,255,0),
        (13,14): (255,130,70), (14,15): (255,130,70), (15,16): (255,130,70),
        (17,18): (255,90,200), (18,19): (255,90,200), (19,20): (255,90,200),
    }
    thick = max(2, size // 55)
    for (s, e), col in bone_map.items():
        cv2.line(canvas, px[s], px[e], col, thick, cv2.LINE_AA)

    # Joints
    tip_r = max(3, size // 30)
    jnt_r = max(2, size // 45)
    for i, (cx, cy) in enumerate(px):
        r = tip_r if i in (4, 8, 12, 16, 20) else jnt_r
        cv2.circle(canvas, (cx, cy), r + 1, (10, 15, 25), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), r, (0, 215, 255) if i in (4, 8, 12, 16, 20) else (225, 235, 245), -1, cv2.LINE_AA)

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


class TTS:
    """Non-blocking Windows SAPI text-to-speech."""
    @staticmethod
    def speak(text: str):
        if not text or not text.strip():
            return
        if sys.platform != "win32":
            logger.info("TTS skipped: SAPI.SpVoice is only supported on Windows.")
            return

        def _run():
            try:
                clean = text.replace('"', '').replace("'", "").strip()
                escaped = clean.replace("`", "``")
                ps = "(New-Object -ComObject SAPI.SpVoice).Speak('" + escaped + "')"
                subprocess.run(
                    ["powershell", "-WindowStyle", "Hidden", "-Command", ps],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                logger.warning("TTS failed: %s", exc)

        threading.Thread(target=_run, daemon=True).start()


class LandmarkSmoother:
    """Optional exponential moving average over 21 (x, y) landmarks; resets on missing hand."""

    def __init__(self, alpha: float = 0.45, enabled: bool = True):
        self.alpha = float(alpha)
        self.enabled = bool(enabled)
        self._prev = None

    def reset(self):
        self._prev = None

    def smooth(self, landmarks):
        if not self.enabled or not landmarks:
            self._prev = None
            return landmarks
        pts = np.array([(l.x, l.y) for l in landmarks], dtype=np.float32)
        if self._prev is None or self._prev.shape != pts.shape:
            self._prev = pts
        else:
            self._prev = self.alpha * pts + (1.0 - self.alpha) * self._prev
        return [type("_Pt", (), {"x": float(x), "y": float(y)})() for x, y in self._prev]


class SignEngine:
    """70-Feature Biomechanical Pose Classifier + Skeleton Renderer."""
    SMOOTH_LANDMARKS = False
    USE_TRUE_ASPECT = False

    def __init__(self, model_path: str, task_path: str, smooth_landmarks: bool = None, use_true_aspect: bool = None):
        self.model_path = model_path
        self.task_path = task_path
        self.model = self._load_model()
        self.detector = self._init_detector()
        self.ready = bool(self.model and self.detector)
        use_smooth = self.SMOOTH_LANDMARKS if smooth_landmarks is None else smooth_landmarks
        self.use_true_aspect = self.USE_TRUE_ASPECT if use_true_aspect is None else use_true_aspect
        self.smoother = LandmarkSmoother(alpha=0.45, enabled=use_smooth)

    def _load_model(self):
        if not os.path.exists(self.model_path):
            return None
        try:
            with open(self.model_path, "rb") as f:
                return pickle.load(f).get("model")
        except (OSError, pickle.UnpicklingError, EOFError, AttributeError) as exc:
            logger.error("Failed to load model %s: %s", self.model_path, exc)
            return None

    def _init_detector(self):
        if not os.path.exists(self.task_path):
            return None
        try:
            from mediapipe.tasks.python import vision as mpv
            opts = mpv.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=self.task_path),
                num_hands=2,
                min_hand_detection_confidence=0.25,
                min_hand_presence_confidence=0.25,
            )
            return mpv.HandLandmarker.create_from_options(opts)
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            logger.error("Failed to initialize hand landmarker %s: %s", self.task_path, exc)
            return None

    def infer(self, frame: np.ndarray):
        """Returns (char, conf, top3, landmarks, latency_ms, bbox)."""
        t0 = time.perf_counter()
        if not self.ready:
            return None, 0.0, [], None, 0.0, None

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.detector.detect(mp_img)
        lat = (time.perf_counter() - t0) * 1000.0

        if not res.hand_landmarks:
            self.smoother.reset()
            return None, 0.0, [], None, lat, None

        hand = self.smoother.smooth(res.hand_landmarks[0])
        feat_w, feat_h = (w, h) if self.use_true_aspect else (1, 1)
        features = extract_biomechanical_features(hand, frame_w=feat_w, frame_h=feat_h, mirror=False)

        xs = [int(l.x * w) for l in hand]
        ys = [int(l.y * h) for l in hand]
        bbox = (
            max(0, min(xs) - 24), max(0, min(ys) - 24),
            min(w, max(xs) + 24), min(h, max(ys) + 24),
        )

        try:
            proba = self.model.predict_proba(features)[0]
            classes = self.model.classes_
            idxs = np.argsort(proba)[::-1]
            top3 = [(str(classes[i]), float(proba[i])) for i in idxs[:3]]
            return str(classes[idxs[0]]), float(proba[idxs[0]]), top3, res.hand_landmarks, lat, bbox
        except Exception:
            return None, 0.0, [], res.hand_landmarks, lat, bbox

    @staticmethod
    def draw_skeleton(frame, multi_landmarks, conf: float = 1.0):
        h, w = frame.shape[:2]
        bone = (34, 197, 94) if conf >= 0.70 else (245, 158, 11) if conf >= 0.42 else (239, 68, 68)
        for hand in multi_landmarks:
            pts = [(int(l.x * w), int(l.y * h)) for l in hand]
            for s, e in CONNECTIONS:
                cv2.line(frame, pts[s], pts[e], bone, 2, cv2.LINE_AA)
            for i, (cx, cy) in enumerate(pts):
                r = 7 if i in (4, 8, 12, 16, 20) else 4
                cv2.circle(frame, (cx, cy), r, (0, 210, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 2, (255, 255, 255), -1, cv2.LINE_AA)


class Debouncer:
    """
    Confidence-gated rolling consensus debouncer with double-letter cooldown.
    Prevents low-confidence transition noise from committing and allows
    repeating letters (e.g. 'HELLO') after holding past repeat_cooldown.
    """
    def __init__(self, window: int = 9, min_votes: int = 5):
        self.history = deque(maxlen=window)
        self.min_votes = min_votes
        self.stable_char = None
        self.stable_frames = 0
        self.committed = False
        self.commit_time = 0.0

    def reset(self):
        self.history.clear()
        self.stable_char = None
        self.stable_frames = 0
        self.committed = False

    def update(self, char, conf: float, hand_present: bool,
               req_frames: int, min_conf: float, repeat_cooldown: float):
        """
        Returns (display_char, progress_0_to_1, committed_char_or_None, status_note)
        """
        now = time.time()
        self.history.append(char)

        if not hand_present:
            self.stable_char = None
            self.stable_frames = 0
            self.committed = False
            return None, 0.0, None, "Show a hand sign to begin"

        counts = Counter(c for c in self.history if c is not None)
        if not counts:
            self.stable_char = None
            self.stable_frames = 0
            self.committed = False
            return None, 0.0, None, "Detecting hand pose..."

        top_char, top_count = counts.most_common(1)[0]
        if top_count < self.min_votes:
            self.stable_frames = max(0, self.stable_frames - 1)
            return top_char, self.stable_frames / max(1, req_frames), None, ASL_HINTS.get(top_char, "")

        if self.stable_char != top_char:
            self.stable_char = top_char
            self.stable_frames = 0
            self.committed = False

        # Allow repeating the same letter (e.g. L -> L) after cooldown
        if self.committed:
            if repeat_cooldown > 0 and (now - self.commit_time) >= repeat_cooldown:
                self.committed = False
                self.stable_frames = 0
            else:
                return top_char, 1.0, None, f"Hold steady to repeat '{top_char}' or change sign"

        # Confidence gate: don't build commit progress on low-confidence noise
        if (conf or 0.0) < min_conf:
            self.stable_frames = max(0, self.stable_frames - 1)
            prog = self.stable_frames / max(1, req_frames)
            return top_char, prog, None, f"Hold clearer ({int((conf or 0)*100)}% < {int(min_conf*100)}%)"

        self.stable_frames += 1
        prog = min(self.stable_frames / max(1, req_frames), 1.0)
        if self.stable_frames >= req_frames:
            self.committed = True
            self.commit_time = now
            return top_char, 1.0, top_char, ASL_HINTS.get(top_char, "")

        return top_char, prog, None, ASL_HINTS.get(top_char, "")
