# Cleanup, Leak-Free Evaluation, Error Handling & Unit Tests (`cleanup` → `main`)

This branch cleans up repository hygiene and licensing, fixes a train/test mirror-augmentation data-leakage bug in `train_model.py`, replaces the inflated `99.8%` README claim with the measured `98.81%` held-out test accuracy (`98.80%` macro F1) backed by `results/metrics.json`, adds in-window error banners for missing model/landmarker/webcam and non-Windows platform guards, archives six superseded scripts into `legacy/`, and introduces a `unittest` suite under `tests/`.

## What Changed & Why

- **Audit & Repo Hygiene (`6df2e9a`, `aa8b92b`, `e90e818`, `edf5626`)**:
  - Verified `.gitignore` coverage for local/personal artifacts (`data/`, `asl_custom_train/`, `asl_extracted/`, `sessions/`, `error.log`, `model.p`, `data.pickle`, `asl_dataset.zip`, `.venv/`, `.agents/`, `skills-lock.json`).
  - Added an MIT `LICENSE` matching the `README.md` badge and tracked audit tasks in `NOTES.md`.
- **Part 1 — Leak-Free Evaluation (`d08ae07`)**:
  - Fixed `train_model.py` to perform the stratified 85/15 split (`seed=42`) on the 24,000 raw samples *before* mirror augmentation (40,800 augmented train vs. 3,600 unaugmented held-out test).
  - Saved full evaluation metrics to `results/metrics.json` (`98.81%` held-out accuracy, `98.80%` macro F1, vs. `99.81%` on the legacy leaky split).
- **Part 2 — Honest README & Provenance Check (`2c42d99`)**:
  - Updated `README.md` to report `98.81%` held-out test accuracy on the offline dataset, removed the false claim that `data.pickle` is tracked, and documented local setup (`dataset_creation.py`, `train_model.py`, `hand_landmarker.task`, Python 3.10–3.12, webcam, and `TODO: source of dataset` for `asl_dataset.zip`).
  - Added `scripts/check_readme_numbers.py` to verify `README.md` percentages match `results/metrics.json`.
- **Part 0 — Shipped Model Swap (`9ed2bba`)**:
  - Backed up the prior `model.p` to `model_old_leaky.p` (gitignored), replaced `model.p` with the leak-free `model_leakfree.p` (100.00% agreement on 200 sampled vectors, 24 classes, 70 features), and noted provenance in `README.md`.
- **Part 1 (Task 4) — Missing Files & Camera Error Handling (`842ce9d`)**:
  - Added `check_startup_requirements()` and an in-window error banner in `app.py` when `model.p`, `hand_landmarker.task`, or the webcam is missing/unusable, plus specific exception logging in `app.py` and `backend.py`.
- **Part 2 (Task 5) — Platform Guards (`e1f2e49`)**:
  - Guarded `SAPI.SpVoice` TTS in `backend.py` and `cv2.CAP_DSHOW` in `app.py` behind `sys.platform == "win32"` so non-Windows platforms do not crash.
- **Part 3 (Task 6) — Archive Superseded Scripts (`e22f4e6`)**:
  - Moved `Data Collection.py`, `Dataset creation.py`, `Model testing.py`, `Training model.py`, `gui using tkinter`, and `create_dummy_model.py` into `legacy/` with `legacy/README.md`.
- **Part 4 (Task 7) — Unit Tests (`99609a4`)**:
  - Added `tests/test_feature_extractor.py` and `tests/test_debouncer.py` (7 `unittest` tests, all passing) and documented `python -m unittest` in `README.md`.
- **Parts 5–6 — Model Provenance & Branch Audit**:
  - Verified `model.p` is byte-identical (`SHA256=576D18AC6DC3607BE612D95D41579B483E477D9B9F19E551411E1FA89EEA868F`) to `model_leakfree.p`, all 54 non-legacy `.py` files compile, all 7 unit tests pass, and `model_old_leaky.p` is ignored and untracked.

## How to Run the Tests

```bash
python -m unittest
```

To verify README numbers against `results/metrics.json`:

```bash
python scripts/check_readme_numbers.py
```

## Known Limitations

- `data.pickle` contains only `data` and `labels` (no person, session, or source-file IDs), so a stratified random split was used and may still share near-duplicate frames from the same person or session.
- Live webcam accuracy across different lighting conditions, backgrounds, and users has not been measured.
- `asl_dataset.zip` download source is marked `TODO: source of dataset` in `README.md`.
- Text-to-speech (`SAPI.SpVoice`) is Windows-only and is skipped with an info log on non-Windows platforms.

## Manual Verification Needed

- [ ] **Missing `model.p` UI banner**: Temporarily rename `model.p` to `model.p.bak`, run `python app.py`, and confirm the window stays open with a red error banner naming `model.p` and `● ENGINE ERROR` status; restore `model.p`.
- [ ] **Missing `hand_landmarker.task` UI banner**: Temporarily rename `hand_landmarker.task` to `hand_landmarker.task.bak`, run `python app.py`, and confirm the red error banner names `hand_landmarker.task` with `● ENGINE ERROR` status; restore `hand_landmarker.task`.
- [ ] **Missing or busy webcam UI banner**: Unplug/disable the webcam (or lock it in another app), run `python app.py`, and confirm the red error banner reports the camera error with `● CAM ERROR` status without crashing.
- [ ] **Non-Windows platform guards**: Run `python app.py` on Linux or macOS, trigger Speak (`Enter`), and confirm no PowerShell/`SAPI.SpVoice` process is invoked and the webcam opens without `cv2.CAP_DSHOW`.
