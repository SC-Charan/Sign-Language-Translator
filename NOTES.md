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
2. [x] Fix the train/test data-leakage bug in `train_model.py` by splitting `raw_data` before mirror augmentation and saving held-out evaluation metrics to `results/metrics.json`.
3. [x] Update `README.md` to report the leak-free held-out accuracy, remove the false claim that `data.pickle` is in the repo, and document how to obtain `asl_dataset.zip` and `hand_landmarker.task`.
4. [x] Add a visible UI error banner in `app.py` when `self.engine.ready` is `False` (missing `model.p` or `hand_landmarker.task`) or when the webcam fails to open.
5. [x] Guard `backend.py` TTS (`SAPI.SpVoice`) for non-Windows platforms or document Windows-only support in `README.md`.
6. [x] Remove or archive broken and legacy duplicate scripts (`Data Collection.py`, `Dataset creation.py`, `Model testing.py`, `Training model.py`, `gui using tkinter`, `create_dummy_model.py`).
7. [x] Add unit tests in `tests/` for `feature_extractor.py` (70-dim output and invariance) and `backend.py` (`Debouncer`).

Audit & Handoff: Verified `model.p` provenance (`SHA256` matches `model_leakfree.p`), ran branch audit (7/7 tests passing, 54 `.py` files compile), and added `PR_DESCRIPTION.md`.
Part 8: Replaced startup `load_asl_poses()` bare except, added `open_camera()` + injectable seams in `app.py`, and added `tests/test_startup_and_platform.py`.

## UI Feature Inventory (`app.py` v5.0)
- **Window & Navbar**: 1600x960 (`minsize` 1240x780), brand title, 4 tabs (`Translator`, `Practice`, `ASL Guide`, `Settings`), live `nav_status` indicator, `error_banner` for missing model/landmarker/camera.
- **Camera Pane (shared by Translator & Practice)**: `LIVE CAMERA FEED` header, `hand_badge` (`HAND DETECTED` / `NO HAND`), `fps_lbl`, `lat_lbl`, aspect-ratio-preserving `canvas` (corner brackets, timestamp, skeleton, bbox, hold arc, flash overlay, no-hand prompt), `PAUSE`/`RESUME` button, `SWITCH CAM` button, `Mirror` checkbox, `Auto-Space` checkbox, `time_lbl` session timer.
- **Translator Panel**: `ACTIVE SIGN` card (`conf_lbl`, 152x152 circular `gauge_canvas` with `gauge_letter` & `gauge_fg_arc`, `hint_lbl`, `hold_bar`, 3 `spec_rows` top-3 probability bars); `TRANSLATION` card (`stat_lbl` letters/words/WPM, `sug_strip` spellcheck suggestion buttons, `hist_strip` recent 12 signs, `textbox` editable buffer, buttons: `SPACE`, `DELETE`, `SPEAK` via `TTS.speak`, `COPY` to clipboard, `EXPORT` to `sessions/session_*.json`, `CLEAR`).
- **Practice Panel**: `GUIDED PRACTICE CHALLENGE` (`prac_score_lbl`, letter tiles `prac_tiles_frame`, `prac_prog` progress bar, `prac_target_lbl`, `prac_pose_lbl` diagram, `prac_hint_lbl`, `prac_hold_bar`, `SPEAK WORD`, `NEXT WORD`, `RESET` buttons).
- **ASL Guide View**: 24-sign scrollable grid (`A`–`Y` excluding `J`, `Z`), `SIGN INSPECTOR` (`guide_title`, `guide_img_lbl`, `guide_hint`, `PRONOUNCE LETTER` TTS button).
- **Settings View**: 4 persisted sliders (`hold_frames` 4–20, `min_confidence` 30–90%, `repeat_cooldown` 0.0–2.5s, `auto_space_delay` 0.6–3.0s) + `RESET DEFAULTS` button.
- **Keyboard Shortcuts**: `<space>` (insert space), `<BackSpace>` (delete char), `<Return>` (speak), `<Escape>` (clear), `<Tab>` (copy) — guarded when typing in `textbox`.
- **Toast Notifications**: Floating `_toast()` pill at bottom center.

## UI Critique (`docs/screenshots/before.png` vs `docs/screenshots/after.png`)
- **What looks good**: All controls (camera `PAUSE`/`SWITCH CAM`/`Mirror`/`Auto-Space`, all 6 translation buttons `SPACE`/`DELETE`/`SPEAK`/`COPY`/`EXPORT`/`CLEAR`, the `Shortcuts` hint line, the `conf_bar` confidence bar, and the bottom `status_bar` showing `CAM: LIVE`, `MODEL: READY`, `TTS: Windows SAPI (win32)`) now fit cleanly within a `1280x720` window without being clipped by the Windows taskbar (whereas `before.png` clipped the bottom of the translation card and camera controls).
- **What still looks off**: In `after.png`, the `Shortcuts:` hint line sits slightly tight against the left/right inner edge of the `TRANSLATION` card, and the `SUGGESTIONS` / `RECENT SIGNS` rows remain blank vertical space until letters are committed. Live Practice, ASL Guide, Settings tabs, and error-banner visuals remain **UNVERIFIED** in screenshots (only Translator tab was captured).

## Part 14: Honest Evaluation (`scripts/evaluate_model.py`)
- **Data provenance & split caveat**: `data.pickle` was generated by `dataset_creation.py` from `asl_dataset.zip` (`Train/<letter>/` and `Test/<letter>/`, up to 1,000/class) and stores only `['data', 'labels']` with no person, session, or source-file metadata. A grouped split is not possible; the stratified random held-out accuracy (`98.81%`, macro F1 `98.80%` on 3,600 samples) may be optimistic because of near-duplicate consecutive frames.
- **Weakest 5 classes (F1)**: `R` (`0.9697`), `P` (`0.9701`), `I` (`0.9764`), `U` (`0.9801`), `N` (`0.9832`).
- **Top confused pairs**: `R->U` (4), `C->H` (2), `I->O` (2), `P->Q` (2), `Q->P` (2), `X->A` (2), `B->H` (1), `B->W` (1), `C->S` (1), `E->P` (1).
- **Artifacts**: `results/eval_report.json` and `results/confusion_matrix.png`.

## Part 15: Compact Model Candidates & Web Export (`train_model_v2.py`)
| Candidate | Held-Out Acc | Macro F1 | Weakest Class (F1) | Exported Size | Eligible (<5 MB) |
|:---|:---|:---|:---|:---|:---|
| `ExtraTreesClassifier(120)` | 98.78% | 98.78% | `P` (0.9699) | 212,010.1 KB | No |
| `MLPClassifier(128,64)+StandardScaler` | **98.92%** | **98.92%** | `I` (0.9697) | **396.3 KB** | **Yes (Winner)** |
| `LogisticRegression+StandardScaler` | 98.44% | 98.44% | `P` (0.9627) | 37.8 KB | Yes |

- Winner `MLPClassifier(128,64)+StandardScaler` saved to `model_v2.p` and exported to `web/model/model.json` (plain-JS forward pass fallback since `skl2onnx`/`onnx`/`torch` are not installed). Provenance recorded in `results/metrics_v2.json`.
- `tests/test_model_export.py` verified 100% class agreement and `<1e-4` probability difference on 500 random `data.pickle` samples.

## Part 16: Perturbation Robustness & Landmark Smoothing (`backend.py`, `tests/test_robustness.py`)
- Added flag-controlled `LandmarkSmoother(alpha=0.45, enabled=False)` (`SignEngine.SMOOTH_LANDMARKS = False` default preserves legacy behavior; resets when hand disappears).
- Synthetic perturbation results on 100 random `data.pickle` samples (`model_v2.p`):
  - `jitter_1pct`: raw `69.8/70` features, `1/100` pred flips | EMA smooth `69.7/70` features, `1/100` pred flips
  - `jitter_3pct`: raw `70.0/70` features, `4/100` pred flips | EMA smooth `69.9/70` features, `1/100` pred flips
  - `rotate_15deg`: raw `40.0/70` features, `0/100` pred flips | EMA smooth `40.0/70` features, `0/100` pred flips
  - `scale_0.7x` & `scale_1.4x`: `0.0/70` features, `0/100` pred flips (both)

## Part 17: JS Port & Parity (`web/js/`, `web/tests/parity.test.js`)
- Ported `feature_extractor.py` to `web/js/features.js` (`extractBiomechanicalFeatures`), `model_v2` forward pass to `web/js/classifier.js` (`SignClassifier`, `loadClassifier`), and `Debouncer` to `web/js/debouncer.js`.
- Generated 55 feature/model cases + 18 debouncer steps in `tests/fixtures/parity.json` via `scripts/gen_parity_fixtures.py` and added `tests/test_parity_fixtures.py` staleness check.
- `node --test web/tests/parity.test.js`: 2/2 passing (`maxFeatureDiff=1.74e-5`, `maxProbDiff=3.59e-7`, 100% class & debouncer agreement).

## Part 18: Browser App (`web/`)
- Added `web/index.html`, `web/css/style.css`, `web/js/app.js`, `web/model/hand_landmarker.task`, and `web/tests/app_logic.test.js`.
- `node --test web/tests/parity.test.js web/tests/app_logic.test.js`: 5/5 passing.
- Live browser DOM, MediaPipe `HandLandmarker`, `getUserMedia`, and `speechSynthesis` behavior are **UNVERIFIED** (no browser launched).

## Part 19: Vercel Readiness (`vercel.json`, `DEPLOY.md`)
- Added root `vercel.json` (`outputDirectory: "web"`, `cleanUrls: true`, immutable `/model/*` cache, `no-cache` for `/index.html`, `Permissions-Policy: camera=(self)`, CSP), `web/robots.txt`, `web/favicon.svg`, and `DEPLOY.md`.

## Part 15b: External Dataset Check (`sid220/asl-now-fingerspelling`, MIT)
- 26 classes (`A`–`Z`), 2,122 JSON files; dropped dynamic `J` (93) and `Z` (155), keeping 1,874 samples across 24 static classes (all valid 21x3 landmarks; 1:1 aspect ratio assumed as approximation since no resolution metadata exists).
- Cross-dataset eval (in-dataset `98.81%` / `98.92%` vs external):
  - `model.p`: `73.69%` unmirrored (`73.82%` F1) | `73.96%` mirrored (`74.25%` F1) — `-25.12%` gap.
  - `model_v2.p`: `76.36%` unmirrored (`76.46%` F1) | `78.01%` mirrored (`78.07%` F1) — `-22.56%` gap.
- `model_v3.p` (`data.pickle` + 80% external) vs `model_v2.p` on held-out splits:
  - `model_v2.p`: `98.92%` orig (`98.92%` F1) | `76.00%` ext 20% (`76.79%` F1).
  - `model_v3.p`: `98.94%` orig (`98.94%` F1) | `96.80%` ext 20% (`96.79%` F1) → promoted to `web/model/model.json` and parity fixtures regenerated.

## Part 20: Deploy Config Fixes (`vercel.json`, `tests/test_deploy_config.py`)
- Switched `/model/(.*)` `Cache-Control` from `immutable` (1 year) to `public, max-age=3600, must-revalidate` so unversioned model files revalidate hourly.
- Added `no-cache` header rule for `/` (for `cleanUrls`) alongside `/index.html`, and set `buildCommand: null`.
- Confirmed `web/js/app.js` pins `MEDIAPIPE_VERSION = "0.10.14"` (exact version matching `requirements.txt` `mediapipe>=0.10.14`) and CSP matches `https://cdn.jsdelivr.net` + `'wasm-unsafe-eval'`.
- Added `tests/test_deploy_config.py` (2/2 passing).

## Part 21: Handedness, Mirror & Aspect-Ratio Audit
| Aspect | Desktop (`app.py` + `backend.py`) | Web (`web/js/app.js`) | Match? |
|:---|:---|:---|:---|
| Handedness label used | Ignored (`res.hand_landmarks[0]`) | Ignored (`res.landmarks[0]`) | Yes |
| Video mirrored for display | `cv2.flip(frame, 1)` when `mirror=True` | CSS `scaleX(-1)` when `mirrorChk.checked` | Yes |
| Landmarks flipped before feature extraction | `mirror=False` (raw unflipped frame) | `mirror=false` (raw `<video>` pixels) | Yes |
| `frameW` / `frameH` passed | `w, h = frame.shape[:2]` | `w = videoWidth || 640, h = videoHeight || 480` | Yes |

- **Mirror convention evidence**: For letter `L`, `data.pickle` (`n=1000`) has `mean(thumb4.x - idx5.x) = -0.1765` (`3.7% > 0`, unmirrored right-hand dominant), while `external_data` (`n=84`) has `+0.0097` (`54.8% > 0`, mixed left/right & mirrored/unmirrored). Because `model_v3` trains on both `mirror=False` and `mirror=True`, `mirror=false` at inference with CSS display mirroring matches training and desktop.
- **Aspect-ratio sensitivity (`model_v3.p`)**:
  - `1:1 (1x1)`: orig `98.94%`, ext 20% `96.80%`
  - `4:3 (640x480)`: orig `98.44%`, ext 20% `95.20%`
  - `16:9 (1280x720)`: orig `95.58%`, ext 20% `88.53%`
  - `9:16 (720x1280)`: orig `94.78%`, ext 20% `86.40%`
  - Variation exceeds 3 pts (`4.16` pts orig, `10.40` pts ext). **Recommendation**: add aspect-ratio augmentation (`4:3`, `16:9`, `9:16`, `1:1`) in future training runs.

## Part 22: Local Browser Verification (`docs/screenshots/web_desktop.png`, `docs/screenshots/web_mobile.png`)
- Served `web/` on `http://localhost` with `vercel.json` headers and ran headless Chrome (`1280x720` and `390x844`).
- Console output (0 CSP violations, 0 JS errors):
  - `GL version: 3.0 (OpenGL ES 3.0 (WebGL 2.0 (OpenGL ES 3.0 Chromium))), renderer: WebKit WebGL` (`vision_wasm_internal.js`)
  - `Graph successfully started running.` (`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm/vision_wasm_internal.js`)
- DOM status: `sb-model: MODEL: READY`, `sb-speech: SPEECH: READY`, `error-text: ""`.
- Fixed narrow-screen navbar wrapping in `web/css/style.css` after inspecting `web_mobile.png` (previously `Video stays on your device` clipped on `390px` width); re-captured `web_mobile.png` and `web_desktop.png` cleanly with no clipping or overlap.
- **UNVERIFIED** in headless Chrome: `CAM: LOADING` did not transition to `CAM: LIVE` or trigger `getUserMedia` permission-denied/no-camera error banners within `--virtual-time-budget=8000`.

## Part 23: Desktop vs. Web Model Documentation
- Desktop (`app.py`) loads `model.p` (`ExtraTreesClassifier(120)` trained on `data.pickle` only); Web (`web/js/app.js`) loads `web/model/model.json` (`model_v3.p`, `MLPClassifier(128,64)` trained on `data.pickle` + 80% external data). Documented in `README.md`, `PR_DESCRIPTION.md`, and `DEPLOY.md`.

## Part 24: Training Geometry Convention & Desktop Width/Height Order
- **`data.pickle` contents**: `dataset_creation.py:77-90` (and `legacy/Dataset creation.py:60-75`) extract normalized relative coordinates `l.x - min(x_)` and `l.y - min(y_)` (42 values zero-padded to 84) with **no** image width/height metadata. Thus `data.pickle` stores normalized landmarks, not 70-dim features.
- **Training convention**: `train_model.py:45,49`, `train_model_v2.py:58,61`, and `scripts/train_model_v3.py:33,36` all call `extract_biomechanical_features(lms, frame_w=1, frame_h=1, ...)` (**1:1 square geometry**). `data_collection.py:26-27` captures `640x480` frames, and `dataset_creation.py` discards resolution when reading `asl_dataset.zip`.
- **Desktop `w, h` order**: `backend.py:216` unpacks `h, w = frame.shape[:2]` and passes `frame_w=w, frame_h=h` at `backend.py:227`; `app.py:1033` also unpacks `h, w = frame.shape[:2]`. `feature_extractor.py:28` computes `(l.x * frame_w, l.y * frame_h)`. Therefore desktop width/height order is **correct** (not swapped). Verified with `test_opencv_shape_unpacking_order_640x480` in `tests/test_feature_extractor.py`.

## Part 25: Consistent Inference Geometry (Approach A)
- **Decision**: Because all training (`train_model.py`, `train_model_v2.py`, `scripts/train_model_v3.py`) used `frame_w=1, frame_h=1` (1:1), switched inference to `1:1` by default behind `USE_TRUE_ASPECT = False` in `backend.py` (`SignEngine.USE_TRUE_ASPECT = False`) and `web/js/app.js` (`export const USE_TRUE_ASPECT = false` + `getInferenceDimensions(w, h)`).
- **Resulting accuracy across camera sizes (flat by construction)**: `orig_held_out = 98.94%`, `ext_held_out_20 = 96.80%` for `1:1`, `640x480`, `1280x720`, and `720x1280` (`maxDiff = 0` in JS pipeline test).

## Part 26: Aspect-Ratio-Augmented `model_v4` (`scripts/train_model_v4.py`, `results/metrics_v4.json`)
- Trained `model_v4.p` (`MLPClassifier(128,64)+StandardScaler`, `SEED=42`, `405,528` bytes exported JSON / `396.0 KB`) with random aspect-ratio augmentation `{1:1, 4:3, 3:4, 16:9, 9:16}` + jitter/rotation on training set only.
- **v3 vs v4 by aspect ratio**:
  - `1:1`: v3 `98.94%` orig (`98.94%` F1, weak `I` 0.9664) / `96.80%` ext (`96.79%` F1, weak `A` 0.7826) | v4 `99.00%` orig (`99.00%` F1, weak `I` 0.9697) / `96.53%` ext (`96.62%` F1, weak `A` 0.8462)
  - `4:3`: v3 `98.44%` orig / `95.20%` ext | v4 `98.94%` orig (`98.94%` F1, weak `I` 0.9764) / `96.53%` ext (`96.62%` F1, weak `T` 0.8750)
  - `16:9`: v3 `95.58%` orig / `88.53%` ext | v4 `98.75%` orig (`98.75%` F1, weak `I` 0.9697) / `94.93%` ext (`95.15%` F1, weak `X` 0.8261)
  - `9:16`: v3 `94.78%` orig / `86.40%` ext | v4 `98.11%` orig (`98.11%` F1, weak `U` 0.9220) / `94.13%` ext (`94.41%` F1, weak `R` 0.7500)
- **Promotion**: `v4` worst-ratio (`94.13%`) > `v3` worst-ratio (`86.40%`), and `1:1` is within `0.3` pts (`+0.06` orig, `-0.27` ext) → promoted to `web/model/model.json`. Kept `USE_TRUE_ASPECT = false` (1:1 inference) because `1:1` still gives the highest accuracy (`99.00%` / `96.53%`), though `v4` also makes `USE_TRUE_ASPECT = true` viable if enabled later.

## Part 27: Final Docs & Suite Verification
- Updated `README.md`, `PR_DESCRIPTION.md`, `DEPLOY.md`, and `scripts/check_readme_numbers.py` for `model_v4.p` (`web/model/model.json`) vs `model.p` (desktop), random-split caveats, and `23` Python + `6` Node passing tests.

## Web Redesign (PART 1): Design System
- Added `web/css/tokens.css` (Material 3-inspired light & dark themes, 8-px grid, system-font stack, `prefers-reduced-motion`) and `web/css/components.css` (buttons, chips, cards, top bar, toggles, meters, snackbar, bottom sheet, tooltips).
- Refactored `web/css/style.css` onto tokens and linked `tokens.css` + `components.css` in `web/index.html`.

## Web Redesign (PART 2): Landing & Layout
- Updated `web/index.html`, `web/css/style.css`, and `web/js/app.js` with sticky top bar (inline SVG logo, theme toggle, settings button, GitHub link), hero with inline-SVG 21-landmark hand illustration, 3-card How It Works, honest Accuracy & Limits, Privacy, 24-sign ASL Guide grid (`ASL_HINTS`), and footer credits.

## Web Redesign (PART 3): Live Recognition Experience
- Added full camera state overlays (`loading model`, `requesting permission`, `permission denied`, `no camera`, `error with retry`, `no hand`), confidence tier text badge (`Waiting` / `High` / `Medium` / `Low confidence`), muted landmark overlay, snackbar notifications, word-suggestion chips (`getWordSuggestions`), speech toggle in settings sheet, and rate-limited `aria-live="polite"` buffer announcer.
- Added unit tests for `getWordSuggestions` and `formatConfidenceTier` in `web/tests/app_logic.test.js`.

## Web Redesign (PART 4): Polish, Accessibility & Verification
- Fixed mobile grid track sizing (`minmax(0, 1fr)`) and `.hide-sm` button centering (`display: none !important` on `<= 640px`).
- Captured 6 screenshots in `docs/screenshots/redesign/` (`1440x900`, `1024x768`, `390x844` in light & dark) with **0** console, CSP, or network errors.
- Lighthouse not installed; manual contrast & focus-order check: high-contrast light (`#111827` on `#ffffff`, `#0b57d0` accent with `#ffffff` text) and dark (`#f0f6fc` on `#161b22`, `#7cacf8` accent with `#062e6f` text) meet WCAG AA; skip link -> top bar -> hero -> live controls -> guide -> footer.
- `web/` size: `8,296,536` bytes (`7.91 MB`, < 10 MB). External URLs in `web/` HTML/CSS/JS are only credit links (`github.com`, `mediapipe.dev`, `huggingface.co`) and the pinned MediaPipe CDN in `web/js/app.js`.
- Note on `390x844` screenshots: headless Chrome on Windows enforced a ~500px minimum outer window width, cropping the right edge of the `390px` PNG. True phone rendering remains **UNVERIFIED** on a real device.

## Two-Hand Tracking & UX Polish
- Set `NUM_HANDS = 2` in `web/js/app.js` (matching desktop `backend.py`), draw skeleton overlays for all detected hands, and added `getHandCountLabel()` (`No hand`, `1 hand detected`, `2 hands detected`).
- Compacted hero spacing so the Live Camera, Active Sign, and Translation workspace sit immediately above the fold on desktop, added `ASL guide` quick-jump button, and added a subtle scale pulse on letter commit (`prefers-reduced-motion` safe).

## Agent Rules (Read at the start of every new chat)
- Make small changes, one task at a time.
- Explain what you changed.
- Never delete files or run destructive commands without asking.
- Keep answers short to save quota.
- Remind the user to commit before big agent edits.
