# 🖐️ Vision Pro — Real-Time Sign Language Translator

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Model Accuracy](https://img.shields.io/badge/Accuracy-99.38%25-brightgreen?style=flat-square)](#model-performance)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks%20Vision-orange?logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![Framework](https://img.shields.io/badge/UI-CustomTkinter-blueviolet)](https://github.com/TomSchimansky/CustomTkinter)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An intelligent, real-time **American Sign Language (ASL)** translator and assistive communication dashboard. Built with **Google MediaPipe**, **Scikit-Learn (Random Forest)**, **CustomTkinter**, and native **Text-to-Speech (TTS)** synthesis, **Vision Pro** bridges the communication gap by translating static hand signs into fluent text and spoken voice.

Developed by **Charan** | Powered by **KMEC**.

---

## 🌟 Key Highlights

- **⚡ 99.38% Real-Time Detection Accuracy**: Trained on 24,000 landmark vectors across 24 ASL alphabet letters (`A` through `Y`, excluding dynamic motion gestures `J` and `Z`).
- **🔮 Luminous Glassmorphic Interface**: High-DPI compliant dark dashboard with fluid video overlays, real-time FPS counter, and latency metrics.
- **🔊 Native Text-to-Speech (TTS)**: Instant voice playback of recognized phrases and sentences with zero external cloud dependencies.
- **🧠 Predictive Word Autocompletion**: Integrated spell-checking and frequency-ranked prefix matching to complete words with a single click.
- **⏱️ Gesture Hold-to-Commit**: 0.65-second steady pose debouncer preventing false triggers and jitter during transitions.
- **🎛️ Interactive Action Toolbar**: Built-in `SPACE`, `DELETE`, `SPEAK`, `CLEAR`, and `PAUSE` controls for seamless sentence composition.

---

## 🏗️ Architecture & Pipeline

```mermaid
flowchart LR
    A["Webcam Video Stream"] --> B["MediaPipe Hand Landmarker"]
    B --> C["21 3D Landmarks Extraction"]
    C --> D["Bounding-Box Normalization & 84D Vector Padding"]
    D --> E["Random Forest Classifier (100 Trees)"]
    E --> F{"Confidence >= 70% & Hold 0.65s?"}
    F -- "Yes" --> G["Commit Character to Buffer"]
    F -- "No" --> A
    G --> H["Predictive SpellChecker Engine"]
    H --> I["CustomTkinter Glassmorphic UI"]
    I --> J["Native Text-to-Speech (TTS)"]
```

---

## 📂 Repository Structure

```plaintext
Sign-Language-Translator/
├── app.py                  # Primary Vision Pro Translator application
├── train_model.py          # Machine learning model training pipeline
├── model_testing.py        # Standalone camera & inference testing tool
├── data_collection.py      # Custom webcam gesture dataset collector
├── dataset_creation.py     # Feature extraction from images into landmark vectors
├── intelligent_extract.py  # Fast dataset extraction utility
├── model.p                 # Pre-trained Random Forest model weights (99.38% acc)
├── hand_landmarker.task    # Google MediaPipe Hand Landmarker model asset
├── data.pickle             # 24,000 preprocessed 84D landmark training samples
├── requirements.txt        # Pinned Python package dependencies
├── .gitignore              # Configured ignore list (omits ~1GB raw images & cache)
└── README.md               # Complete project documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites
- **Python**: 3.10, 3.11, or 3.12 recommended.
- **Hardware**: Standard USB or built-in webcam.

### 2. Installation
Clone the repository and install the dependencies:

```bash
git clone https://github.com/SC-Charan/Sign-Language-Translator.git
cd Sign-Language-Translator

# Optional: Create and activate a virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

### 3. Launching the Translator

To start the full graphical application:
```bash
python app.py
```

To run a lightweight OpenCV-only camera test (no GUI):
```bash
python model_testing.py
```

---

## 📊 Model Performance

| Metric | Value |
| :--- | :--- |
| **Model Type** | Random Forest Classifier (`n_estimators=100`) |
| **Feature Dimensionality** | 84 normalized coordinates ($x, y$ coordinates $\times$ 2 hands) |
| **Dataset Size** | 24,000 verified landmark samples |
| **Classes Covered** | 24 ASL Letters (`A` through `Y`, excluding `J` & `Z`) |
| **Validation Accuracy** | **99.38%** (Stratified 80/20 train-test split) |
| **Average Latency** | **18 - 28 ms** per frame on standard CPU |

To retrain the model locally:
```bash
python train_model.py
```

---

## 🎮 Controls & Interface Guide

| Control | Description |
| :--- | :--- |
| **START SYSTEM / STOP SYSTEM** | Toggles the webcam stream and sign recognition pipeline. |
| **PAUSE FEED** | Pauses video ingestion while preserving the current translated text. |
| **SPACE ␣** | Commits the current word and appends a space. |
| **DELETE ⌫** | Deletes the last entered character or corrects mistypes. |
| **SPEAK 🔊** | Triggers native text-to-speech engine to vocalize the translated sentence. |
| **CLEAR** | Clears the output buffer and resets word suggestions. |
| **SUGGESTION CHIPS** | Click any top-ranking prediction word to auto-fill. |

---

## 💡 Troubleshooting

- **Camera Not Opening**: Ensure your webcam is not in use by other software (Zoom, Teams, etc.). You can change the camera index in `app.py` from `cv2.VideoCapture(0)` to `1` or `2` if using an external USB webcam.
- **No Signs Detected**: Ensure proper lighting on your hand and position your palm clearly inside the camera frame. The cyan hand skeleton overlay will appear as soon as a hand is detected.

---

## 👤 Author & Acknowledgments

- **Lead Developer**: **Charan** ([@SC-Charan](https://github.com/SC-Charan))
- **Institution**: **KMEC**
- **Libraries**: [MediaPipe](https://mediapipe.dev/), [OpenCV](https://opencv.org/), [Scikit-Learn](https://scikit-learn.org/), [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter), [pyspellchecker](https://github.com/barrust/pyspellchecker)

---

## 📄 License
This project is licensed under the MIT License.
