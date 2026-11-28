"""
Vision Pro — High-Tier Biomechanical Sign Language Camera Tester
Uses 70 rotation, scale, distance, and both-hands invariant biomechanical features.
Pure OpenCV + MediaPipe — 60 FPS real-time execution.
"""

import os
import cv2
import pickle
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from feature_extractor import extract_biomechanical_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model.p')
TASK_PATH = os.path.join(BASE_DIR, 'hand_landmarker.task')

def main():
    print("=" * 65)
    print("  Vision Pro — High-Tier Biomechanical Camera Tester (60 FPS)")
    print("=" * 65)

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return

    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)['model']

    base_options = mp_python.BaseOptions(model_asset_path=TASK_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.2,
        min_hand_presence_confidence=0.2
    )
    detector = mp_vision.HandLandmarker.create_from_options(options)

    # DirectShow initialization on Windows
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    print("Camera running! Hold up any ASL sign (A-Y). Press 'Q' to exit.")

    # High-tier color palette for aesthetic joint rendering
    COLORS = {
        'thumb': (0, 165, 255),    # Orange
        'index': (255, 212, 0),    # Cyan
        'middle': (0, 255, 128),   # Green
        'ring': (255, 100, 50),    # Blue
        'pinky': (200, 50, 255),   # Magenta
        'palm': (255, 255, 255)    # White
    }

    connections = [
        ((0, 1), COLORS['thumb']), ((1, 2), COLORS['thumb']), ((2, 3), COLORS['thumb']), ((3, 4), COLORS['thumb']),
        ((0, 5), COLORS['index']), ((5, 6), COLORS['index']), ((6, 7), COLORS['index']), ((7, 8), COLORS['index']),
        ((5, 9), COLORS['palm']), ((9, 10), COLORS['middle']), ((10, 11), COLORS['middle']), ((11, 12), COLORS['middle']),
        ((9, 13), COLORS['palm']), ((13, 14), COLORS['ring']), ((14, 15), COLORS['ring']), ((15, 16), COLORS['ring']),
        ((13, 17), COLORS['palm']), ((17, 18), COLORS['pinky']), ((18, 19), COLORS['pinky']), ((19, 20), COLORS['pinky']),
        ((0, 17), COLORS['palm'])
    ]

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = detector.detect(mp_img)

        display = cv2.flip(frame, 1)

        if res.hand_landmarks:
            for hand in res.hand_landmarks:
                # 1. Draw multi-colored futuristic skeleton
                for (s, e), color in connections:
                    p1, p2 = hand[s], hand[e]
                    # Since display is flipped horizontally: x_flip = w - 1 - int(x * w)
                    pt1 = (w - 1 - int(p1.x * w), int(p1.y * h))
                    pt2 = (w - 1 - int(p2.x * w), int(p2.y * h))
                    cv2.line(display, pt1, pt2, color, 3, cv2.LINE_AA)

                for idx, l in enumerate(hand):
                    cx = w - 1 - int(l.x * w)
                    cy = int(l.y * h)
                    cv2.circle(display, (cx, cy), 6, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(display, (cx, cy), 4, (0, 212, 255), -1, cv2.LINE_AA)

                # 2. Extract 70 biomechanical invariants
                features = extract_biomechanical_features(hand, frame_w=w, frame_h=h, mirror=False)

                try:
                    proba = model.predict_proba(features)[0]
                    classes = model.classes_
                    top_indices = np.argsort(proba)[::-1]

                    top1_char = classes[top_indices[0]]
                    top1_prob = proba[top_indices[0]]
                    top2_char = classes[top_indices[1]]
                    top2_prob = proba[top_indices[1]]

                    # 3. Floating HUD Card over hand
                    xs = [w - 1 - int(l.x * w) for l in hand]
                    ys = [int(l.y * h) for l in hand]
                    bx1, bx2 = max(0, min(xs) - 25), min(w, max(xs) + 25)
                    by1, by2 = max(0, min(ys) - 25), min(h, max(ys) + 25)

                    # Hand bounding box
                    cv2.rectangle(display, (bx1, by1), (bx2, by2), (0, 212, 255), 2)

                    # HUD Card above hand
                    hud_h = 45
                    hud_w = 170
                    hud_y = max(hud_h + 10, by1 - 10)
                    cv2.rectangle(display, (bx1, hud_y - hud_h), (bx1 + hud_w, hud_y), (15, 20, 30), -1)
                    cv2.rectangle(display, (bx1, hud_y - hud_h), (bx1 + hud_w, hud_y), (0, 212, 255), 2)

                    # Text & confidence badge
                    cv2.putText(display, f"{top1_char}", (bx1 + 10, hud_y - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(display, f"{int(top1_prob * 100)}% | #{top2_char}:{int(top2_prob * 100)}%",
                                (bx1 + 45, hud_y - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
                except Exception:
                    pass

        # Header Info Banner
        cv2.rectangle(display, (0, 0), (w, 50), (10, 14, 23), -1)
        cv2.putText(display, "VISION PRO  |  Biomechanical Engine  |  Press 'Q' to Exit", (25, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 212, 255), 2, cv2.LINE_AA)

        cv2.imshow("Vision Pro — High-Tier Biomechanical Camera Tester", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
