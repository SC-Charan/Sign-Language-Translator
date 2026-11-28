"""
Vision Pro — Ultra-Fast Standalone Sign Language Camera Tester
Inspired by computervisioneng / MediaPipe standard architecture.
Zero GUI overhead — Pure OpenCV + MediaPipe + Random Forest.
"""

import os
import cv2
import pickle
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model.p')
TASK_PATH = os.path.join(BASE_DIR, 'hand_landmarker.task')

def main():
    print("=" * 60)
    print("  Vision Pro — Pure OpenCV Sign Language Detector")
    print("=" * 60)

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

    # Open camera with DirectShow
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Error: Could not open any camera.")
        return

    print("Camera initialized successfully!")
    print("Hold any ASL alphabet sign in front of the camera.")
    print("Press 'Q' to quit.\n")

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),        # Index
        (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
        (9, 13), (13, 14), (14, 15), (15, 16), # Ring
        (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
        (0, 17)                                 # Base
    ]

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = detector.detect(mp_img)

        if res.hand_landmarks:
            for hand_landmarks in res.hand_landmarks:
                # 1. Draw Bones & Joints
                for s, e in connections:
                    p1, p2 = hand_landmarks[s], hand_landmarks[e]
                    pt1 = (int(p1.x * w), int(p1.y * h))
                    pt2 = (int(p2.x * w), int(p2.y * h))
                    cv2.line(frame, pt1, pt2, (255, 212, 0), 2, cv2.LINE_AA)

                for l in hand_landmarks:
                    cx, cy = int(l.x * w), int(l.y * h)
                    cv2.circle(frame, (cx, cy), 5, (0, 212, 255), -1, cv2.LINE_AA)

                # 2. Extract Aspect-Invariant Landmarks
                xs = [l.x for l in hand_landmarks]
                ys = [l.y for l in hand_landmarks]
                min_x, min_y = min(xs), min(ys)
                px_x = [(l.x - min_x) * w for l in hand_landmarks]
                px_y = [(l.y - min_y) * h for l in hand_landmarks]
                scale = max(max(px_x), max(px_y)) or 1.0

                vec = []
                for i in range(21):
                    vec.extend([px_x[i] / scale, px_y[i] / scale])
                vec += [0.0] * 42
                vec = np.array(vec[:84], dtype=np.float32).reshape(1, -1)

                # 3. Predict Gesture
                try:
                    proba = model.predict_proba(vec)[0]
                    pred = model.predict(vec)[0]
                    conf = float(np.max(proba))

                    # 4. Draw HUD Bounding Box and Label
                    bx1 = max(0, int(min_x * w) - 20)
                    by1 = max(0, int(min_y * h) - 20)
                    bx2 = min(w, int(max(xs) * w) + 20)
                    by2 = min(h, int(max(ys) * h) + 20)

                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 0), 3)
                    label = f"{pred} ({int(conf * 100)}%)"

                    # Label badge
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                    cv2.rectangle(frame, (bx1, max(0, by1 - 35)), (bx1 + tw + 10, by1), (0, 255, 0), -1)
                    cv2.putText(frame, label, (bx1 + 5, max(20, by1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
                except Exception:
                    pass

        # Mirror for user display
        display = cv2.flip(frame, 1)

        # Header overlay
        cv2.putText(display, "Vision Pro - Press 'Q' to quit", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 212, 255), 2, cv2.LINE_AA)

        cv2.imshow("Sign Language Detector - Press Q to Exit", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
