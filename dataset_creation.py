"""
Landmark Dataset Generator
Processes ASL dataset images directly or from archive, extracting 84D MediaPipe hand landmark vectors.
Saves extracted features to data.pickle for training.
"""

import os
import cv2
import pickle
import zipfile
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(BASE_DIR, 'asl_dataset.zip')
TASK_PATH = os.path.join(BASE_DIR, 'hand_landmarker.task')
OUTPUT_PATH = os.path.join(BASE_DIR, 'data.pickle')

MAX_IMAGES_PER_CLASS = 1000
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def init_detector():
    base_options = mp_python.BaseOptions(model_asset_path=TASK_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        running_mode=mp_vision.RunningMode.IMAGE,
        min_hand_detection_confidence=0.1,
        min_hand_presence_confidence=0.1
    )
    return mp_vision.HandLandmarker.create_from_options(options)

def main():
    print("=" * 60)
    print("  Landmark Extraction Pipeline")
    print("=" * 60)

    if not os.path.exists(ZIP_PATH):
        print(f"Dataset archive not found: {ZIP_PATH}")
        return

    detector = init_detector()
    data = []
    labels = []

    with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
        all_files = zip_ref.namelist()

        for letter in LETTERS:
            matches = [
                f for f in all_files
                if (f.startswith(f"Train/{letter}/") or f.startswith(f"Test/{letter}/"))
                and "__MACOSX" not in f
                and (f.endswith('.jpg') or f.endswith('.png'))
            ]

            count = 0
            for file_path in matches:
                if count >= MAX_IMAGES_PER_CLASS:
                    break

                with zip_ref.open(file_path) as file:
                    img_data = file.read()
                    img_array = np.frombuffer(img_data, np.uint8)
                    frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

                    if frame is None:
                        continue

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    res = detector.detect(mp_img)

                    if res.hand_landmarks:
                        landmarks = res.hand_landmarks[0]
                        x_ = [l.x for l in landmarks]
                        y_ = [l.y for l in landmarks]
                        min_x, min_y = min(x_), min(y_)

                        data_aux = []
                        for l in landmarks:
                            data_aux.extend([l.x - min_x, l.y - min_y])

                        if len(data_aux) == 42:
                            data_aux.extend([0.0] * 42)

                        data.append(data_aux[:84])
                        labels.append(letter)
                        count += 1

            print(f"Class '{letter}': {count} landmark vectors extracted.")

    print(f"\nTotal extracted landmark samples: {len(data)}")
    with open(OUTPUT_PATH, 'wb') as f:
        pickle.dump({'data': data, 'labels': labels}, f)

    print(f"Saved dataset to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
