"""Generate deterministic parity fixtures (features, model_v2 predictions, debouncer sequences)."""

import json
import os
import pickle
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import backend
from backend import Debouncer
from feature_extractor import extract_biomechanical_features

DATA_PATH = os.path.join(BASE_DIR, "data.pickle")
MODEL_V2_PATH = os.path.join(BASE_DIR, "model_v4.p")
FIXTURE_PATH = os.path.join(BASE_DIR, "tests", "fixtures", "parity.json")


def build_fixtures() -> dict:
    with open(DATA_PATH, "rb") as f:
        raw_data = pickle.load(f)["data"]
    with open(MODEL_V2_PATH, "rb") as f:
        model_v2 = pickle.load(f)["model"]

    rng = np.random.default_rng(42)
    indices = rng.choice(len(raw_data), size=55, replace=False)

    feature_cases = []
    # Explicit left/right + mirror=False/True + aspect-ratio cases
    sample0 = raw_data[0]
    xs0 = sample0[0:42:2]
    ys0 = sample0[1:42:2]
    explicit_configs = [
        (False, 640, 480, 1.0, 0.0, 0.0),
        (True, 640, 480, 1.0, 0.0, 0.0),
        (False, 1280, 720, 1.0, 0.0, 0.0),
        (True, 1280, 720, 1.0, 0.0, 0.0),
        (False, 720, 1280, 1.0, 0.0, 0.0),
        (True, 720, 1280, 1.0, 0.0, 0.0),
    ]
    for cfg_idx, (mirror, frame_w, frame_h, scale, dx, dy) in enumerate(explicit_configs):
        lms = [
            SimpleNamespace(x=float(xs0[i] * scale + dx), y=float(ys0[i] * scale + dy), z=0.0)
            for i in range(21)
        ]
        feats = extract_biomechanical_features(lms, frame_w=frame_w, frame_h=frame_h, mirror=mirror)
        probs = model_v2.predict_proba(feats)[0]
        pred_cls = str(model_v2.classes_[int(np.argmax(probs))])
        feature_cases.append({
            "id": int(cfg_idx),
            "frame_w": frame_w,
            "frame_h": frame_h,
            "mirror": mirror,
            "landmarks": [[float(l.x), float(l.y), float(l.z)] for l in lms],
            "features": [float(v) for v in feats[0]],
            "predicted_class": pred_cls,
            "probabilities": [float(p) for p in probs],
        })

    offset = len(explicit_configs)
    for idx_pos, idx in enumerate(indices):
        sample = raw_data[int(idx)]
        xs = sample[0:42:2]
        ys = sample[1:42:2]
        mirror = bool(idx_pos % 3 == 1)
        frame_w, frame_h = (640, 480) if idx_pos % 2 == 0 else (1280, 720)
        dx = 0.12 if idx_pos % 5 == 0 else 0.0
        dy = -0.07 if idx_pos % 5 == 0 else 0.0
        scale = 1.35 if idx_pos % 7 == 0 else 1.0

        lms = [
            SimpleNamespace(x=float(xs[i] * scale + dx), y=float(ys[i] * scale + dy), z=0.0)
            for i in range(21)
        ]
        feats = extract_biomechanical_features(lms, frame_w=frame_w, frame_h=frame_h, mirror=mirror)
        probs = model_v2.predict_proba(feats)[0]
        pred_cls = str(model_v2.classes_[int(np.argmax(probs))])

        feature_cases.append({
            "id": int(offset + idx_pos),
            "frame_w": frame_w,
            "frame_h": frame_h,
            "mirror": mirror,
            "landmarks": [[float(l.x), float(l.y), float(l.z)] for l in lms],
            "features": [float(v) for v in feats[0]],
            "predicted_class": pred_cls,
            "probabilities": [float(p) for p in probs],
        })

    # Scripted debouncer sequence with explicit timestamps
    now = [100.0]
    deb_steps = [
        # (dt, char, conf, hand_present, req_frames, min_conf, repeat_cooldown)
        (0.03, "A", 0.90, True, 9, 0.55, 1.0),
        (0.03, "A", 0.90, True, 9, 0.55, 1.0),
        (0.03, "A", 0.90, True, 9, 0.55, 1.0),
        (0.03, "A", 0.90, True, 9, 0.55, 1.0),
        (0.03, "A", 0.90, True, 9, 0.55, 1.0),  # 5th vote -> stable_frames=1
        (0.03, "A", 0.40, True, 9, 0.55, 1.0),  # low conf -> decrements
        (0.03, "A", 0.92, True, 9, 0.55, 1.0),
        (0.03, "A", 0.92, True, 9, 0.55, 1.0),
        (0.03, "A", 0.92, True, 9, 0.55, 1.0),
        (0.03, "A", 0.92, True, 9, 0.55, 1.0),
        (0.03, "A", 0.92, True, 9, 0.55, 1.0),
        (0.03, "A", 0.92, True, 9, 0.55, 1.0),
        (0.03, "A", 0.92, True, 9, 0.55, 1.0),
        (0.03, "A", 0.92, True, 9, 0.55, 1.0),
        (0.03, "A", 0.92, True, 9, 0.55, 1.0),  # commits 'A'
        (0.40, "A", 0.92, True, 9, 0.55, 1.0),  # cooldown active
        (0.70, "A", 0.92, True, 9, 0.55, 1.0),  # cooldown elapsed -> restarts
        (0.03, None, 0.0, False, 9, 0.55, 1.0), # no hand resets
    ]

    debouncer_cases = []
    with patch.object(backend.time, "time", side_effect=lambda: now[0]):
        deb = Debouncer(window=9, min_votes=5)
        for dt, ch, conf, hp, req_f, min_c, rep_cd in deb_steps:
            now[0] += dt
            disp, prog, committed, note = deb.update(ch, conf, hp, req_f, min_c, rep_cd)
            debouncer_cases.append({
                "timestamp": round(now[0], 6),
                "input": {
                    "char": ch,
                    "conf": conf,
                    "hand_present": hp,
                    "req_frames": req_f,
                    "min_conf": min_c,
                    "repeat_cooldown": rep_cd,
                },
                "expected": {
                    "display_char": disp,
                    "progress": float(prog),
                    "committed_char": committed,
                    "note": note,
                },
            })

    return {
        "feature_cases": feature_cases,
        "debouncer_cases": debouncer_cases,
    }


def main():
    payload = build_fixtures()
    os.makedirs(os.path.dirname(FIXTURE_PATH), exist_ok=True)
    with open(FIXTURE_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(
        f"Wrote {len(payload['feature_cases'])} feature cases and "
        f"{len(payload['debouncer_cases'])} debouncer cases to {FIXTURE_PATH}"
    )


if __name__ == "__main__":
    main()
