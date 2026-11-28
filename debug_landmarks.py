import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os

# Create a landmarker instance
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    running_mode=vision.RunningMode.IMAGE,
    min_hand_detection_confidence=0.1,
    min_hand_presence_confidence=0.1
)
detector = vision.HandLandmarker.create_from_options(options)

# Load the input image
image_path = 'data/testingData/A/11.jpg'
if not os.path.exists(image_path):
    print(f"File not found: {image_path}")
    exit()

img = cv2.imread(image_path)
if img is None:
    print(f"Failed to load image: {image_path}")
    exit()

print(f"Image shape: {img.shape}")

# Convert the image to RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Load the input image from a numpy array
mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

# Detect hand landmarks from the input image
results = detector.detect(mp_image)

# Process the results
if results.hand_landmarks:
    print(f"Detected {len(results.hand_landmarks)} hands.")
    for i, landmarks in enumerate(results.hand_landmarks):
        print(f"Hand {i} has {len(landmarks)} landmarks.")
else:
    print("No hand landmarks detected.")
