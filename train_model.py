"""
Model Training Script for Sign Language Alphabet Classifier
Trains a Random Forest Classifier on extracted 84-dimensional MediaPipe hand landmarks.
"""

import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data.pickle')
MODEL_PATH = os.path.join(BASE_DIR, 'model.p')

def main():
    print("=" * 60)
    print("  Vision Pro — Model Training Pipeline")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        print(f"Error: Dataset not found at {DATA_PATH}")
        print("Please run dataset_creation.py first to extract landmarks.")
        return

    print(f"Loading preprocessed landmarks from: {DATA_PATH} ...")
    with open(DATA_PATH, 'rb') as f:
        data_dict = pickle.load(f)

    data = np.asarray(data_dict['data'], dtype=np.float32)
    labels = np.asarray(data_dict['labels'])

    print(f"Total samples: {len(data)}")
    print(f"Feature vector dimension: {data.shape[1] if len(data.shape) > 1 else 'N/A'}")
    unique_classes = np.unique(labels)
    print(f"Total classes ({len(unique_classes)}): {', '.join(sorted(unique_classes))}")

    # Split dataset into training and test sets (stratified)
    print("\nSplitting dataset (80% Train, 20% Test, Stratified)...")
    x_train, x_test, y_train, y_test = train_test_split(
        data, labels, test_size=0.20, shuffle=True, stratify=labels, random_state=42
    )

    print(f"Training set size: {len(x_train)}")
    print(f"Test set size: {len(x_test)}")

    # Train Random Forest
    print("\nTraining Random Forest Classifier (n_estimators=100)...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(x_train, y_train)

    # Evaluate
    print("\nEvaluating model performance...")
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n--> Overall Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save trained model
    print(f"Saving trained model weights to: {MODEL_PATH} ...")
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump({'model': model}, f)

    print("Training pipeline completed successfully!")

if __name__ == "__main__":
    main()
