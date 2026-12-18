import cv2
import mediapipe as mp
import numpy as np
import pickle

# Load the trained model
with open('model.p', 'rb') as f:
    model_dict = pickle.load(f)
model = model_dict['model']

# Initialize MediaPipe Tasks API
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

base_options = mp_python.BaseOptions(model_asset_path='hand_landmarker.task')
options = mp_vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
detector = mp_vision.HandLandmarker.create_from_options(options)

def draw_landmarks_cv2(image, hand_landmarks):
    for landmark in hand_landmarks:
        x = int(landmark.x * image.shape[1])
        y = int(landmark.y * image.shape[0])
        cv2.circle(image, (x, y), 5, (0, 255, 0), -1)

# Initialize OpenCV camera
cap = cv2.VideoCapture(0)  # Change the index if necessary (try 1 or 2 if 0 doesn't work)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

while True:
    ret, frame = cap.read()

    if not ret or frame is None:
        print("Error: Couldn't capture frame. Make sure the camera is accessible.")
        break

    # Convert the image to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    results = detector.detect(mp_image)

    if results.hand_landmarks:
        for landmarks in results.hand_landmarks:
            # Extract hand landmarks
            x_ = []
            y_ = []
            for i in range(len(landmarks)):
                x = landmarks[i].x
                y = landmarks[i].y
                x_.append(x)
                y_.append(y)

            data_aux = []
            for i in range(len(landmarks)):
                x = landmarks[i].x
                y = landmarks[i].y
                data_aux.append(x - min(x_))
                data_aux.append(y - min(y_))

            # Ensure data has the correct length (84)
            if len(data_aux) < 84:
                data_aux = np.pad(data_aux, (0, 84 - len(data_aux)))  # Pad with zeros if shorter
            elif len(data_aux) > 84:
                data_aux = data_aux[:84]  # Truncate if longer

            data_aux = np.array(data_aux).reshape(1, -1)
            prediction_proba = model.predict_proba(data_aux)
            prediction = model.predict(data_aux)

            # Get the index of the class with the highest probability
            predicted_class = np.argmax(prediction_proba)
            confidence = prediction_proba[0][predicted_class]

            # Display the predicted class and confidence
            label = str(prediction[0])
            cv2.putText(frame, f'Hand Sign: {label}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f'Confidence: {confidence:.2f}', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Draw hand landmarks
            draw_landmarks_cv2(frame, landmarks)

    # Display the frame with hand landmarks and prediction
    cv2.imshow('Hand Sign Detection', frame)

    # Press 'q' to quit the camera stream
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close windows
cap.release()
cv2.destroyAllWindows()
