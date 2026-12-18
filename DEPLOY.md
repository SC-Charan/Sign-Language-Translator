# Deploying Sign Language Studio (Web) to Vercel

`web/vercel.json` (and root `vercel.json`) configure Vercel to serve the static `web/` directory with no build step (`buildCommand: null`), `cleanUrls`, `Permissions-Policy: camera=(self)`, a strict `Content-Security-Policy`, `no-cache` on `/` and `/index.html`, and `public, max-age=3600, must-revalidate` caching for `/model/*`.

## 1. Connect & Configure on Vercel

1. Go to **Vercel Dashboard → Add New… → Project** and import your GitHub repository (`Sign-language-detection-main`).
2. **Root Directory**: Set to **`web`** (important — if left as `.`, Vercel's Git build detects the desktop `app.py` at the repo root and fails with `PYTHON_ENTRYPOINT_NOT_FOUND`).
3. **Framework Preset**: Select **Other**.
4. **Build and Output Settings**:
   - **Build Command**: Leave empty.
   - **Output Directory**: Leave empty / default (`.`, since Root Directory is `web`).
5. **Production Branch**: Deploy `main` after merging `cleanup` into `main` (or deploy `cleanup` as a preview branch first).
6. Click **Deploy**. No environment variables or serverless functions are needed.

## 2. How to Roll Back

1. Open the project in **Vercel Dashboard → Deployments**.
2. Locate the previous healthy deployment, click **⋯ → Instant Rollback** (or **Promote to Production**).

## 3. Automated Checks Completed Before Deploy

- `python -m unittest` (23 Python unit tests covering feature extraction, debouncer, model export parity, robustness, startup/platform guards, deploy config, and UI harness).
- `node --test web/tests/parity.test.js web/tests/app_logic.test.js` (6 Node tests verifying JS/Python feature, classifier, debouncer, and `1:1` geometry parity plus buffer/shortcut/error helpers).
- Web model (`web/model/model.json`, exported from `model_v4.p`) size is `396.0 KB` (`web/` total ~`7.88 MB`). All published accuracy numbers come from random splits without signer IDs.

## 4. Owner Post-Deploy Checklist (Real Browser Required)

- [ ] Open the deployed HTTPS URL and verify the browser prompts for **camera permission** (`Permissions-Policy: camera=(self)`).
- [ ] Confirm `MODEL: READY` appears in the bottom status bar and MediaPipe HandLandmarker initializes without CSP errors in DevTools Console.
- [ ] Hold a known ASL sign (e.g. `A`, `B`, `L`, `V`) in front of the webcam and verify the skeleton overlay, confidence bar, and committed letter in the text buffer.
- [ ] Click **Speak** (or press `Enter`) and confirm Web Speech API audio plays (or shows a clear unsupported message if the browser lacks `speechSynthesis`).
- [ ] Test **Mirror**, **Pause**, **Space**, **Backspace**, **Copy**, and **Clear** buttons + keyboard shortcuts, and check mobile portrait layout.
