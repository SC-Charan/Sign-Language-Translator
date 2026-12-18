# Project Notes

## Project Goal
> _To be confirmed by user_ — Currently a Python real-time American Sign Language (ASL) Translator (`Sign-language-detection-main`).

## Folder Layout
- `app.py`, `backend.py`, `config.py` — Main CustomTkinter dashboard & ASL translation backend
- `feature_extractor.py`, `intelligent_extract.py`, `debug_landmarks.py` — MediaPipe hand landmark & 70-feature extraction
- `data_collection.py`, `dataset_creation.py`, `train_model.py`, `model_testing.py` — Dataset pipeline & ExtraTreesClassifier training/testing
- `test_camera.py`, `create_dummy_model.py`, `run.bat` — Utilities & Windows launcher
- `data/`, `asl_custom_train/`, `asl_extracted/`, `sessions/`, `.venv/` — Datasets, training artifacts, session exports, virtual env (gitignored)
- `.agents/skills/` — Project-local Antigravity skills (`frontend-design`, `pptx`, `docx`, `pdf`)

## Current Task
Prioritized audit task list (privacy, honest accuracy, and reproducibility first):
1. [x] Verify and gitignore any personal data or untracked local artifacts (`asl_custom_train/`, `asl_extracted/`, `data/`, `sessions/`, `error.log`) and add a `LICENSE` file matching the README badge.
2. Fix the train/test data-leakage bug in `train_model.py` by splitting `raw_data` into train and held-out test sets *before* mirror augmentation, and save real evaluation metrics to a tracked `results/metrics.json`.
3. Update `README.md` to reflect the leak-free held-out accuracy, remove the false claim that `data.pickle` is in the repo, and document how to obtain `asl_dataset.zip` and `hand_landmarker.task`.
4. Add graceful UI error banners and fallback handling in `app.py` when `model.p`, `hand_landmarker.task`, or a webcam is missing.
5. Guard `backend.py` TTS (`SAPI.SpVoice`) and `app.py` `cv2.CAP_DSHOW` for non-Windows platforms or document Windows-only support in `README.md`.
6. Archive or remove legacy duplicate scripts (`Data Collection.py`, `Dataset creation.py`, `Model testing.py`, `Training model.py`, `gui using tkinter`, `create_dummy_model.py`).
7. Add basic unit tests in `tests/` for `feature_extractor.py` (70-dim output, invariance) and `backend.py` (`Debouncer`).

## Agent Rules (Read at the start of every new chat)
- Make small changes, one task at a time.
- Explain what you changed.
- Never delete files or run destructive commands without asking.
- Keep answers short to save quota.
- Remind the user to commit before big agent edits.
