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
Workspace setup complete. Ready for development (commit before big edits).

## Agent Rules (Read at the start of every new chat)
- Make small changes, one task at a time.
- Explain what you changed.
- Never delete files or run destructive commands without asking.
- Keep answers short to save quota.
- Remind the user to commit before big agent edits.
