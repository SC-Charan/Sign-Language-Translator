"""
Standalone OpenCV Camera & Model Testing Script
Uses the same 70-feature biomechanical extractor as app.py.
Runs real-time hand landmark prediction in an OpenCV window.
Press 'Q' to exit.
"""

import os
import cv2
import pickle
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from feature_extractor import extract_biomechanical_features

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model.p')
TASK_PATH  = os.path.join(BASE_DIR, 'hand_landmarker.task')

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]

def main():
    print("=" * 60)
    print("  Sign Language Translator — Biomechanical Camera Tester")
    print("=" * 60)

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return

    with open(MODEL_PATH, 'rb') as f:
        pkg = pickle.load(f)
    model = pkg['model']
    print(f"Model loaded: {type(model).__name__} | "
          f"features_in={model.n_features_in_} | classes={list(model.classes_)}")

    base_options = mp_python.BaseOptions(model_asset_path=TASK_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.2,
        min_hand_presence_confidence=0.2
    )
    detector = mp_vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Camera running! Hold any ASL sign (A-Y). Press 'Q' to exit.\n")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        frame  = cv2.flip(frame, 1)
        h, w   = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res    = detector.detect(mp_img)

        # Header bar
        cv2.rectangle(frame, (0, 0), (w, 52), (8, 12, 20), -1)
        cv2.putText(frame, "Sign Language Translator  |  Biomechanical Engine  |  Press Q to exit",
                    (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 212, 255), 2, cv2.LINE_AA)

        if res.hand_landmarks:
            for hand in res.hand_landmarks:
                pts = [(w - 1 - int(l.x * w), int(l.y * h)) for l in hand]

                # Skeleton
                for s, e in CONNECTIONS:
                    cv2.line(frame, pts[s], pts[e], (255, 212, 0), 2, cv2.LINE_AA)
                for i, (cx, cy) in enumerate(pts):
                    r = 7 if i in (4, 8, 12, 16, 20) else 4
                    cv2.circle(frame, (cx, cy), r, (0, 212, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (cx, cy), 2, (255, 255, 255), -1, cv2.LINE_AA)

                # 70-dim features (mirror=False since we pass original hand,
                # but display is flipped so bbox needs to be mirrored)
                features = extract_biomechanical_features(hand, frame_w=w, frame_h=h, mirror=False)

                try:
                    proba   = model.predict_proba(features)[0]
                    classes = model.classes_
                    idxs    = np.argsort(proba)[::-1]

                    top1_char = str(classes[idxs[0]])
                    top1_prob = float(proba[idxs[0]])
                    top2_char = str(classes[idxs[1]])
                    top2_prob = float(proba[idxs[1]])

                    # Bounding box (mirrored)
                    xs = [w - 1 - int(l.x * w) for l in hand]
                    ys = [int(l.y * h) for l in hand]
                    bx1 = max(0,  min(xs) - 25)
                    bx2 = min(w,  max(xs) + 25)
                    by1 = max(0,  min(ys) - 25)
                    by2 = min(h,  max(ys) + 25)

                    col = (34, 197, 94)  if top1_prob >= 0.70 else \
                          (245, 158, 11) if top1_prob >= 0.45 else \
                          (239, 68, 68)
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), col, 2, cv2.LINE_AA)

                    # HUD card
                    card_h, card_w = 50, 185
                    card_y = max(card_h + 60, by1 - 8)
                    cv2.rectangle(frame, (bx1, card_y - card_h), (bx1 + card_w, card_y), (10, 15, 28), -1)
                    cv2.rectangle(frame, (bx1, card_y - card_h), (bx1 + card_w, card_y), col, 2)

                    cv2.putText(frame, top1_char, (bx1 + 10, card_y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(frame, f"{int(top1_prob*100)}%  |  #{top2_char}: {int(top2_prob*100)}%",
                                (bx1 + 55, card_y - 14),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 200), 1, cv2.LINE_AA)
                    print(f"\r  {top1_char}  {int(top1_prob*100)}%  |  #{top2_char}: {int(top2_prob*100)}%   ", end="", flush=True)

                except Exception:
                    pass

        cv2.imshow("Sign Language Translator — Biomechanical Tester", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
