# 🖐️ Sign Language Translator — Real-Time ASL

[![Python](https://img.shields.io/badge/Python-3.10%20|%203.11%20|%203.12-blue?logo=python)](https://www.python.org/)
[![Accuracy](https://img.shields.io/badge/Accuracy-99.8%25-brightgreen)](#model-performance)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks%20Vision-orange?logo=google)](https://developers.google.com/mediapipe)
[![UI](https://img.shields.io/badge/UI-CustomTkinter-blueviolet)](https://github.com/TomSchimansky/CustomTkinter)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A **high-tier, real-time American Sign Language (ASL) translator** that turns hand signs into text and speech instantly. Features a live camera viewport with animated skeleton overlay, a giant animated letter display, session statistics, clipboard copy, file export, and predictive word suggestions — all in a sleek dark dashboard.

Developed by **Charan** · Powered by **KMEC**

---

## ✨ What Makes It High-Tier

| Feature | Detail |
|:---|:---|
| **70 Biomechanical Features** | Wrist-relative coords, 15 joint angles, 10 fingertip distances, 5 wrist distances — scale & rotation invariant |
| **99.8% Accuracy** | ExtraTreesClassifier (120 trees) trained on 48,000 augmented samples |
| **Animated Sign → Text** | Giant live letter display flashes on commit; holds a progress arc before committing |
| **Confidence Color Coding** | Skeleton & letter turn 🟢 green ≥70%, 🟡 amber ≥45%, 🔴 red below |
| **Hand-not-detected overlay** | Shows a ghost prompt when no hand is in frame |
| **Session Stats** | Live letter count, word count, and session timer |
| **Keyboard Shortcuts** | Space, Backspace, Enter (Speak), Escape (Clear), Tab (Copy) |
| **Copy / Export** | Copy translation to clipboard or save as timestamped `.txt` |
| **Predictive Suggestions** | Frequency-ranked prefix matching via pyspellchecker |
| **TTS** | Instant Windows SAPI speech synthesis, non-blocking |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["Webcam (60 FPS)"] --> B["MediaPipe Hand Landmarker"]
    B --> C["21 Landmarks (x,y)"]
    C --> D["70 Biomechanical Features\n(scale/rotation invariant)"]
    D --> E["ExtraTrees Classifier\n120 trees · 99.8% acc"]
    E --> F{"Hold-to-Commit\n9-frame arc"}
    F -- Stable --> G["Letter → Text Buffer"]
    G --> H["Spellcheck Suggestions"]
    H --> I["CustomTkinter Dark Dashboard"]
    I --> J["TTS / Copy / Export"]
```

---

## 📂 Repository Structure

```
Sign-Language-Translator/
├── app.py                  # Main application — full-tier UI
├── train_model.py          # Model training pipeline (70-dim ExtraTrees)
├── feature_extractor.py    # 70 biomechanical invariant features
├── model_testing.py        # Standalone OpenCV tester (no GUI)
├── test_camera.py          # Raw multi-color skeleton camera tester
├── dataset_creation.py     # Extract landmarks from dataset zip
├── data_collection.py      # Collect custom hand sign images
├── model.p                 # Pre-trained ExtraTrees model (99.8% acc)
├── hand_landmarker.task    # Google MediaPipe Hand Landmarker asset
├── data.pickle             # 24,000 landmark training samples
├── requirements.txt        # Python dependencies
├── run.bat                 # One-click Windows launcher
└── README.md
```

---

## 🚀 Quick Start

### 1. Prerequisites
- **Python** 3.10 / 3.11 / 3.12
- A webcam (built-in or USB)

### 2. Install

```bash
git clone https://github.com/SC-Charan/Sign-Language-Translator.git
cd Sign-Language-Translator

# Create virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

pip install -r requirements.txt
```

### 3. Get the model

The trained model (`model.p`, ~108 MB) exceeds GitHub's file size limit and is **not stored in the repo**.
Generate it locally in ~2 minutes:

```bash
python train_model.py
```

This reads `data.pickle`, trains an ExtraTreesClassifier (120 trees) on 48,000 samples, and writes `model.p`.

> **Note:** `data.pickle` (~11 MB) **is** included in the repo and contains all 24,000 pre-extracted landmark vectors.

### 4. Run

**Option A — Double-click launcher (Windows):**
```
run.bat
```

**Option B — Command line:**
```bash
python app.py
```

**Option C — Lightweight OpenCV-only tester (no GUI):**
```bash
python model_testing.py
```

---

## 📊 Model Performance

| Metric | Value |
|:---|:---|
| **Model** | ExtraTreesClassifier (120 trees) |
| **Feature Dimensions** | 70 biomechanical invariants |
| **Dataset** | 48,000 samples (24k original + 24k mirrored for left-hand support) |
| **Classes** | 24 ASL letters (A–Y, excluding dynamic J & Z) |
| **Validation Accuracy** | **≥ 99.8%** (stratified 85/15 split) |
| **Inference Latency** | ~12–25 ms per frame on standard CPU |

To retrain from scratch:
```bash
python train_model.py
```

---

## 🎮 Controls & Keyboard Shortcuts

| Action | Button | Keyboard |
|:---|:---|:---|
| Insert space | SPACE ␣ | `Space` |
| Delete last character | DELETE ⌫ | `Backspace` |
| Speak translation (TTS) | SPEAK 🔊 | `Enter` |
| Copy to clipboard | COPY 📋 | `Tab` |
| Export to file | EXPORT 💾 | — |
| Clear buffer | CLEAR | `Escape` |
| Pause camera feed | ⏸ PAUSE | — |
| Switch camera | 🔀 SWITCH CAM | — |
| Toggle mirror view | Mirror checkbox | — |

---

## 💡 Tips for Best Results

- **Lighting** — Ensure your hand is well-lit and clearly visible.
- **Distance** — Keep your hand 30–60 cm from the webcam.
- **Hold steady** — The commit arc fills over ~0.5 seconds of holding the sign.
- **Mirror mode** — Enabled by default; turn it off if using an external webcam facing you.
- **Multiple cameras** — Click **SWITCH CAM** to cycle between connected webcams.

## 💡 Troubleshooting

| Issue | Fix |
|:---|:---|
| Camera not opening | Close other apps using the webcam (Zoom, Teams). Try SWITCH CAM. |
| No hand detected | Ensure good lighting. Keep hand clearly in frame. |
| Wrong letters | Retrain: `python train_model.py` |
| `model.p` version warning | Model was saved with a different sklearn version — retrain to fix |

---

## 👤 Author

**Charan** · [@SC-Charan](https://github.com/SC-Charan) · **KMEC**

Libraries: [MediaPipe](https://mediapipe.dev/) · [OpenCV](https://opencv.org/) · [Scikit-Learn](https://scikit-learn.org/) · [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) · [pyspellchecker](https://github.com/barrust/pyspellchecker)

---

## 📄 License

MIT License — free to use, modify, and distribute.
