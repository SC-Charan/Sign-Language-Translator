import os
import cv2
import mediapipe as mp
import pickle
import numpy as np
import zipfile
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Initialize MediaPipe Hands using Tasks API
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    running_mode=vision.RunningMode.IMAGE,
    min_hand_detection_confidence=0.1,
    min_hand_presence_confidence=0.1
)
detector = vision.HandLandmarker.create_from_options(options)

ZIP_PATH = 'asl_dataset.zip'
MAX_IMAGES_PER_CLASS = 1000

data = []
labels = []
letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

print(f"Direct-Zip Scanning Initiated: {ZIP_PATH}")

with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
    all_files = zip_ref.namelist()
    
    for letter in letters:
        print(f"Processing letter: {letter}")
        
        # Look for files in Train and Test folders
        matches = [f for f in all_files if (f.startswith(f"Train/{letter}/") or f.startswith(f"Test/{letter}/")) 
                   and not "__MACOSX" in f and (f.endswith('.jpg') or f.endswith('.png'))]
        
        count = 0
        for file_path in matches:
            if count >= MAX_IMAGES_PER_CLASS:
                break
            
            # Read image directly from zip
            with zip_ref.open(file_path) as file:
                img_data = file.read()
                img_array = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                
                if frame is not None:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    
                    # Detect landmarks
                    results = detector.detect(mp_image)
                    
                    if results.hand_landmarks:
                        # Use first hand detected
                        landmarks = results.hand_landmarks[0]
                        data_aux = []
                        x_ = [l.x for l in landmarks]
                        y_ = [l.y for l in landmarks]
                        
                        for i in range(len(landmarks)):
                            data_aux.append(landmarks[i].x - min(x_))
                            data_aux.append(landmarks[i].y - min(y_))
                            
                        # Ensure standard legnth (84)
                        if len(data_aux) == 42: # Single hand
                            data_aux.extend([0]*42) # Pad with zeros for second hand consistency
                            
                        data.append(data_aux[:84])
                        labels.append(letter)
                        count += 1
                        
                        if count % 100 == 0:
                            print(f"  {letter}: {count}/{MAX_IMAGES_PER_CLASS} landmarks extracted.")

print("Total samples collected:", len(data))

# Save data
with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print("Data collection and saving complete.")
