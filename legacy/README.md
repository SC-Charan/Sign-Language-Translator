# Legacy / Superseded Scripts

These scripts are archived here for reference and are superseded by the current pipeline in the repository root:

- `Data Collection.py` — Early webcam image capture script; superseded by `../data_collection.py`.
- `Dataset creation.py` — Early 84-dim landmark extractor; superseded by `../dataset_creation.py`.
- `Training model.py` — Early `RandomForestClassifier` trainer on 84-dim vectors; superseded by `../train_model.py` (70-dim `ExtraTreesClassifier`).
- `Model testing.py` — Early OpenCV tester expecting 84-dim vectors; superseded by `../model_testing.py` and `../app.py`.
- `gui using tkinter` — Broken legacy launcher importing a removed `ModernSignUI` class; superseded by `../app.py` and `../run.bat`.
- `create_dummy_model.py` — Helper that writes a stub `DummyModel` (`'A'` only) to `model.p`; superseded by `../train_model.py`.
