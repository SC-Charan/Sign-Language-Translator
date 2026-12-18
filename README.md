# 🖐️ Sign Language Translator — Real-Time ASL

[![Python](https://img.shields.io/badge/Python-3.10%20|%203.11%20|%203.12-blue?logo=python)](https://www.python.org/)
[![Accuracy](https://img.shields.io/badge/Held--Out%20Accuracy-98.81%25-brightgreen)](#model-performance)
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
| **98.81% Held-Out Accuracy** | ExtraTreesClassifier (120 trees) trained on 40,800 augmented training samples; 98.81% held-out test accuracy on the offline dataset (3,600 samples) |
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
    D --> E["ExtraTrees Classifier\n120 trees · 98.81% acc"]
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
├── model.p                 # Generated locally by train_model.py (not tracked)
├── hand_landmarker.task    # Google MediaPipe Hand Landmarker asset (tracked)
├── data.pickle             # Generated locally by dataset_creation.py (not tracked)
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

### 3. Get the data and train the model

Neither `data.pickle` nor `model.p` is tracked in Git. `hand_landmarker.task` **is** tracked in the repo, and you generate `data.pickle` and `model.p` locally:

1. Obtain `asl_dataset.zip` (**TODO: source of dataset**) and place it in the project root.
2. Extract landmarks into `data.pickle`:
   ```bash
   python dataset_creation.py
   ```
3. Train the ExtraTreesClassifier and generate `model.p` locally (this splits raw samples 85/15 before mirror augmentation and writes evaluation metrics to `results/metrics.json`):
   ```bash
   python train_model.py
   ```
   `model.p` is produced by `train_model.py` with the held-out evaluation in `results/metrics.json`.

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

### 5. Run Tests

```bash
python -m unittest
```

### UI Preview

![Sign Language Studio UI](docs/screenshots/after.png)

### 6. Browser / Web Version (`web/`)

A zero-build, 100% client-side static web version lives in `web/` (webcam via `getUserMedia`, MediaPipe `HandLandmarker` loaded from a pinned CDN, plain-JS `MLPClassifier(128,64)` from `web/model/model.json` exported from `model_v4.p`, and Web Speech API TTS — **video itself is processed locally** and never leaves your device).

- Run JS parity & logic tests:
  ```bash
  node --test web/tests/parity.test.js web/tests/app_logic.test.js
  ```
- Deploy to Vercel using `vercel.json` / `web/vercel.json` and [DEPLOY.md](DEPLOY.md).

#### Design

The web app uses a zero-build Material-3-inspired design system (`web/css/tokens.css`, `web/css/components.css`, `web/css/style.css`) with automatic light/dark themes (`prefers-color-scheme` + manual toggle saved in `localStorage`), an 8-px spacing grid, 44-px touch targets, reduced-motion support, accessible `aria-live` announcements, and a system UI font stack (no external font requests or CDNs).

---

## 📊 Model Performance

> **Realistic Estimate for Unseen People:** On the independent external dataset (`sid220/asl-now-fingerspelling`), the desktop `model.p` achieves **73.69%** cross-dataset accuracy (`results/external_eval.json`). Because `data.pickle` has no signer IDs, this cross-dataset score is the realistic estimate for unseen people.

| Metric | Value |
|:---|:---|
| **Desktop Model (`model.p`)** | ExtraTreesClassifier (120 trees) · **73.69%** cross-dataset accuracy (unseen external data); **98.81%** held-out on the original dataset only (Macro F1: **98.80%**) |
| **Compact Web Model (`model_v4.p` / `web/model/model.json`)** | MLPClassifier (128, 64) + StandardScaler · **99.00%** held-out on the original dataset only; **96.53%** on the external 20% split (trained on 80% of the same external dataset it was tested on, so likely optimistic; no signer IDs exist to separate people; worst-ratio **94.13%**, **396.0 KB**) |
| **Feature Dimensions** | 70 biomechanical invariants (`1:1` inference geometry, `USE_TRUE_ASPECT = False`) |
| **Dataset** | 24,000 raw samples (split 85/15: 20,400 train → 40,800/61,200 augmented train; 3,600 unaugmented held-out test) |
| **Classes** | 24 ASL letters (A–Y, excluding dynamic J & Z) |
| **Inference Latency** | ~12–25 ms per frame on standard CPU |

> **Limitation:** `data.pickle` and `sid220/asl-now-fingerspelling` contain no person, session, or signer IDs, so all published accuracy figures come from random splits and may be optimistic due to near-duplicate frames. Live webcam performance in different lighting or with other people has not been measured.

> **Desktop vs. Web Models:** The desktop app (`app.py`) loads `model.p` (`ExtraTreesClassifier`, trained on `data.pickle` only), whereas the web app (`web/`) loads `web/model/model.json` (exported from `model_v4.p`, a compact `MLPClassifier(128,64)` trained on `data.pickle` + 80% of `sid220/asl-now-fingerspelling` with aspect-ratio augmentation so it fits under 5 MB and generalizes across datasets and camera ratios). All published in-dataset accuracy numbers come from random splits; the cross-dataset external-evaluation numbers (~74–78% for `model.p` / `model_v2.p`) are a more realistic indicator of accuracy on new people.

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

## 🙏 Credits

- **External Dataset**: Landmark samples for cross-dataset evaluation and web adaptation are from [sid220/asl-now-fingerspelling](https://huggingface.co/datasets/sid220/asl-now-fingerspelling) (MIT License).
- **Libraries & Fonts**: [MediaPipe](https://mediapipe.dev/) · [pyspellchecker](https://github.com/barrust/pyspellchecker) · [OpenCV](https://opencv.org/) · [Scikit-Learn](https://scikit-learn.org/) · [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) · System UI font stack (0 external font bytes)

---

## 👤 Author

**Charan** · [@SC-Charan](https://github.com/SC-Charan) · **KMEC**

---

## 📄 License

MIT License — free to use, modify, and distribute.
