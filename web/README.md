# Sign Language Studio — Static Web App (`web/`)

Zero-build, client-side ASL recognition app using MediaPipe Tasks Vision (`@mediapipe/tasks-vision`) and a plain-JavaScript neural network (`model/model.json`).

- `index.html` — Static entry page
- `css/style.css` — Responsive dark theme matching the desktop studio palette
- `js/features.js` — 70-dim biomechanical feature extractor (port of `../feature_extractor.py`)
- `js/classifier.js` — Plain-JS MLP forward pass (`model/model.json`)
- `js/debouncer.js` — Rolling-consensus debouncer (port of `../backend.py`)
- `js/app.js` — Webcam (`getUserMedia`), MediaPipe `HandLandmarker`, canvas skeleton, text buffer & Web Speech API TTS
- `model/model.json` — Exported `MLPClassifier(128,64)+StandardScaler` weights (396 KB)
- `tests/` — `node:test` parity and unit tests
