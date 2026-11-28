"""
Standalone OpenCV Camera & Model Testing Script
Runs real-time hand landmark prediction directly in an OpenCV window without the GUI.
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
    print("  Vision Pro — Standalone OpenCV Camera Tester")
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

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Camera initialized. Press 'Q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = detector.detect(mp_image)

        if res.hand_landmarks:
            for landmarks in res.hand_landmarks:
                x_coords = [l.x for l in landmarks]
                y_coords = [l.y for l in landmarks]
                min_x, min_y = min(x_coords), min(y_coords)

                data_aux = []
                for l in landmarks:
                    data_aux.extend([l.x - min_x, l.y - min_y])
                    # Draw points
                    cx, cy = int(l.x * w), int(l.y * h)
                    cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

                # Ensure length 84
                vec = np.array(data_aux, dtype=np.float32).reshape(1, -1)
                if vec.shape[1] < 84:
                    vec = np.pad(vec, ((0, 0), (0, 84 - vec.shape[1])), 'constant')
                else:
                    vec = vec[:, :84]

                try:
                    proba = model.predict_proba(vec)[0]
                    pred = model.predict(vec)[0]
                    conf = float(np.max(proba))

                    label = str(pred)
                    cv2.putText(frame, f"Sign: {label} ({conf*100:.1f}%)", (20, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
                except Exception:
                    pass

        cv2.imshow('Sign Language Detection - Standalone Test', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
