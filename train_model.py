"""
Model Training Script for Sign Language Alphabet Classifier
Trains a Scale-Invariant, Both-Hands Augmented Random Forest Classifier (48,000 samples).
"""

import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data.pickle')
MODEL_PATH = os.path.join(BASE_DIR, 'model.p')

def main():
    print("=" * 60)
    print("  Vision Pro — 10x Robust Model Training Pipeline")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        print(f"Error: Dataset not found at {DATA_PATH}")
        return

    with open(DATA_PATH, 'rb') as f:
        data_dict = pickle.load(f)

    raw_data = data_dict['data']
    raw_labels = data_dict['labels']

    aug_data = []
    aug_labels = []

    print("Extracting scale-invariant features & augmenting with horizontal mirroring...")
    for sample, label in zip(raw_data, raw_labels):
        xs = sample[0:42:2]
        ys = sample[1:42:2]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        scale = max(w, h) or 1.0

        # Normal unit-scale
        norm = []
        for i in range(21):
            norm.extend([(xs[i] - min(xs)) / scale, (ys[i] - min(ys)) / scale])
        norm += [0.0] * 42
        aug_data.append(norm[:84])
        aug_labels.append(label)

        # Mirror unit-scale (supports left & right hands)
        flip_xs = [scale - ((xs[i] - min(xs)) / scale) * scale for i in range(21)]
        min_fx = min(flip_xs)
        norm_flip = []
        for i in range(21):
            norm_flip.extend([(flip_xs[i] - min_fx) / scale, (ys[i] - min(ys)) / scale])
        norm_flip += [0.0] * 42
        aug_data.append(norm_flip[:84])
        aug_labels.append(label)

    print(f"Total training samples: {len(aug_data)} across 24 ASL classes.")

    x_train, x_test, y_train, y_test = train_test_split(
        aug_data, aug_labels, test_size=0.15, random_state=42, stratify=aug_labels
    )

    print("Fitting Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n--> Model Accuracy: {accuracy * 100:.2f}%\n")
    print(classification_report(y_test, y_pred))

    with open(MODEL_PATH, 'wb') as f:
        pickle.dump({'model': model}, f)

    print(f"Successfully saved model to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
