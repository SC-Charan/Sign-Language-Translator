"""
Custom Dataset Collection Script
Captures webcam images for target sign language classes with live on-screen countdown and prompt.
"""

import os
import cv2
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data', 'custom_dataset')

# Target gesture classes to collect
LABELS = ['A', 'B', 'C']
SAMPLES_PER_CLASS = 300

def main():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("=" * 60)
    print("  Sign Language Data Collection Tool")
    print("=" * 60)
    print(f"Target classes: {', '.join(LABELS)}")
    print(f"Samples per class: {SAMPLES_PER_CLASS}")
    print("Press 'Q' to start capturing each class.\n")

    for label in LABELS:
        class_dir = os.path.join(DATA_DIR, label)
        os.makedirs(class_dir, exist_ok=True)

        # Wait for user confirmation before starting each class
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)

            cv2.putText(
                frame, f"Ready for class '{label}'. Press 'Q' to begin!", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2
            )
            cv2.imshow('Data Collection', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Capture samples
        count = 0
        while count < SAMPLES_PER_CLASS:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)

            img_path = os.path.join(class_dir, f"{count}.jpg")
            cv2.imwrite(img_path, frame)

            cv2.putText(
                frame, f"Recording '{label}': {count + 1}/{SAMPLES_PER_CLASS}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 212, 255), 2
            )
            cv2.imshow('Data Collection', frame)

            count += 1
            if cv2.waitKey(20) & 0xFF == ord('q'):
                print(f"Skipped remaining for class {label}.")
                break

        print(f"Class '{label}' collection complete ({count} images saved).")
        time.sleep(1.0)

    cap.release()
    cv2.destroyAllWindows()
    print("Data collection completed successfully!")

if __name__ == "__main__":
    main()
