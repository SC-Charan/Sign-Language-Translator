/**
 * Browser Sign Language Studio — webcam, MediaPipe HandLandmarker, classifier, debouncer & UI.
 */

import { extractBiomechanicalFeatures } from "./features.js";
import { loadClassifier } from "./classifier.js";
import { ASL_HINTS, Debouncer } from "./debouncer.js";

const MEDIAPIPE_VERSION = "0.10.14";
const MEDIAPIPE_CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}`;
export const USE_TRUE_ASPECT = false;
export const NUM_HANDS = 2;

export function getHandCountLabel(handCount) {
  if (handCount >= 2) return { badge: `${handCount} hands detected`, status: `HAND: ${handCount}`, cls: "chip chip-success" };
  if (handCount === 1) return { badge: "1 hand detected", status: "HAND: 1", cls: "chip chip-success" };
  return { badge: "No hand", status: "HAND: NONE", cls: "chip" };
}

export function getInferenceDimensions(videoWidth, videoHeight, useTrueAspect = USE_TRUE_ASPECT) {
  return useTrueAspect ? [videoWidth, videoHeight] : [1, 1];
}

const CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export function isSecureCameraContext(isSecureContext, hostname) {
  return Boolean(isSecureContext) || hostname === "localhost" || hostname === "127.0.0.1";
}

export function formatErrorMessage(code, detail = "") {
  switch (code) {
    case "INSECURE_CONTEXT":
      return "Camera requires HTTPS (or localhost). Open this page over HTTPS.";
    case "NO_CAMERA":
      return "No webcam found. Connect a camera and click Retry.";
    case "PERMISSION_DENIED":
      return "Camera permission denied. Allow camera access in your browser settings and click Retry.";
    case "UNSUPPORTED_RUNTIME":
      return "WebGL/WASM or getUserMedia is not supported in this browser.";
    case "MODEL_FAILED":
      return `Failed to load classifier model (${detail}). Click Retry.`;
    case "MEDIAPIPE_FAILED":
      return `Failed to load MediaPipe HandLandmarker (${detail}). Click Retry.`;
    default:
      return detail || "Unexpected error. Click Retry.";
  }
}

export function applyBufferAction(text, action, char = "") {
  switch (action) {
    case "append":
      return text + char;
    case "space":
      return text + " ";
    case "backspace":
      return text.length > 0 ? text.slice(0, -1) : "";
    case "clear":
      return "";
    default:
      return text;
  }
}

export function handleShortcutKey(key, isInputFocused) {
  if (key === "Escape") return "clear";
  if (key === "Tab") return "copy";
  if (isInputFocused) return null;
  if (key === " ") return "space";
  if (key === "Backspace") return "backspace";
  if (key === "Enter") return "speak";
  return null;
}

const COMMON_WORDS = [
  "HELLO", "HELP", "THANK", "THANKS", "PLEASE", "GOOD", "YES", "NAME",
  "LOVE", "SIGN", "PEACE", "WORLD", "WATER", "FRIEND", "LEARN", "HOME",
];

export function getWordSuggestions(bufferText, limit = 3) {
  const parts = String(bufferText || "").split(/\s+/);
  const prefix = parts[parts.length - 1].toUpperCase();
  if (!prefix) return [];
  return COMMON_WORDS.filter((w) => w.startsWith(prefix) && w !== prefix).slice(0, limit);
}

export function formatConfidenceTier(conf, handPresent) {
  if (!handPresent) return { label: "Waiting", cls: "chip" };
  if (conf >= 0.7) return { label: "High", cls: "chip chip-success" };
  if (conf >= 0.55) return { label: "Medium", cls: "chip chip-warn" };
  return { label: "Low confidence", cls: "chip chip-error" };
}

function drawSkeleton(ctx, landmarks, width, height, mirror, conf) {
  const color = conf >= 0.7 ? "rgba(20, 108, 46, 0.78)" : conf >= 0.42 ? "rgba(154, 91, 0, 0.78)" : "rgba(179, 38, 30, 0.78)";
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.25;
  for (const [s, e] of CONNECTIONS) {
    const a = landmarks[s];
    const b = landmarks[e];
    const ax = (mirror ? 1 - a.x : a.x) * width;
    const bx = (mirror ? 1 - b.x : b.x) * width;
    ctx.beginPath();
    ctx.moveTo(ax, a.y * height);
    ctx.lineTo(bx, b.y * height);
    ctx.stroke();
  }
  ctx.fillStyle = "rgba(11, 87, 208, 0.85)";
  for (let i = 0; i < landmarks.length; i++) {
    const lm = landmarks[i];
    const x = (mirror ? 1 - lm.x : lm.x) * width;
    const y = lm.y * height;
    const r = i === 4 || i === 8 || i === 12 || i === 16 || i === 20 ? 4.5 : 2.8;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }
}

async function initApp() {
  const els = {
    errorBanner: document.getElementById("error-banner"),
    errorText: document.getElementById("error-text"),
    retryBtn: document.getElementById("retry-btn"),
    video: document.getElementById("webcam"),
    canvas: document.getElementById("overlay"),
    cameraState: document.getElementById("camera-state"),
    stateIcon: document.getElementById("state-icon"),
    stateTitle: document.getElementById("state-title"),
    stateDesc: document.getElementById("state-desc"),
    stateProgress: document.getElementById("state-progress"),
    stateActionBtn: document.getElementById("state-action-btn"),
    noHand: document.getElementById("no-hand-overlay"),
    handBadge: document.getElementById("hand-badge"),
    fpsBadge: document.getElementById("fps-badge"),
    pauseBtn: document.getElementById("pause-btn"),
    switchCamBtn: document.getElementById("switch-cam-btn"),
    mirrorChk: document.getElementById("mirror-chk"),
    autospaceChk: document.getElementById("autospace-chk"),
    sheetMirrorChk: document.getElementById("sheet-mirror-chk"),
    sheetAutospaceChk: document.getElementById("sheet-autospace-chk"),
    sheetSpeechChk: document.getElementById("sheet-speech-chk"),
    confTier: document.getElementById("conf-tier"),
    confLabel: document.getElementById("conf-label"),
    letterDisplay: document.getElementById("letter-display"),
    confBar: document.getElementById("conf-bar"),
    holdBar: document.getElementById("hold-bar"),
    hintLabel: document.getElementById("hint-label"),
    top3List: document.getElementById("top3-list"),
    suggestionChips: document.getElementById("suggestion-chips"),
    statsLabel: document.getElementById("stats-label"),
    textBuffer: document.getElementById("text-buffer"),
    bufferLive: document.getElementById("buffer-live"),
    snackbar: document.getElementById("snackbar"),
    spaceBtn: document.getElementById("space-btn"),
    bkspBtn: document.getElementById("bksp-btn"),
    speakBtn: document.getElementById("speak-btn"),
    copyBtn: document.getElementById("copy-btn"),
    clearBtn: document.getElementById("clear-btn"),
    sbCam: document.getElementById("sb-cam"),
    sbModel: document.getElementById("sb-model"),
    sbHand: document.getElementById("sb-hand"),
    sbFps: document.getElementById("sb-fps"),
    sbSpeech: document.getElementById("sb-speech"),
  };

  const featureBuf = new Float32Array(70);
  const debouncer = new Debouncer(9, 5);
  let classifier = null;
  let handLandmarker = null;
  let stream = null;
  let devices = [];
  let deviceIdx = 0;
  let paused = false;
  let lastHandTime = performance.now();
  let autoSpaced = false;
  let emaFps = 0;
  let lastFrameTime = performance.now();

  let snackTimer = null;
  let lastLiveAnnounce = 0;

  const showSnackbar = (msg) => {
    if (!els.snackbar) return;
    els.snackbar.textContent = msg;
    els.snackbar.classList.add("is-visible");
    if (snackTimer) clearTimeout(snackTimer);
    snackTimer = setTimeout(() => els.snackbar.classList.remove("is-visible"), 2200);
  };

  const setCameraState = ({ visible = true, icon = "◎", title = "", desc = "", loading = false, showRetry = false }) => {
    if (!els.cameraState) return;
    els.cameraState.classList.toggle("hidden", !visible);
    if (!visible) return;
    if (els.stateIcon) els.stateIcon.textContent = icon;
    if (els.stateTitle) els.stateTitle.textContent = title;
    if (els.stateDesc) els.stateDesc.textContent = desc;
    els.stateProgress?.classList.toggle("hidden", !loading);
    els.stateActionBtn?.classList.toggle("hidden", !showRetry);
  };

  const showError = (msg) => {
    els.errorText.textContent = msg;
    els.errorBanner.classList.remove("hidden");
  };
  const hideError = () => els.errorBanner.classList.add("hidden");

  const renderSuggestions = () => {
    if (!els.suggestionChips) return;
    els.suggestionChips.textContent = "";
    const suggestions = getWordSuggestions(els.textBuffer.value);
    for (const word of suggestions) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.textContent = word;
      chip.setAttribute("aria-label", `Insert word ${word}`);
      chip.addEventListener("click", () => {
        const val = els.textBuffer.value;
        const idx = val.search(/\S+$/);
        els.textBuffer.value = (idx >= 0 ? val.slice(0, idx) : val) + word + " ";
        updateBufferStats();
        showSnackbar(`Inserted ${word}`);
      });
      els.suggestionChips.appendChild(chip);
    }
  };

  const updateBufferStats = () => {
    const len = els.textBuffer.value.replace(/\s+/g, "").length;
    els.statsLabel.textContent = `${len} letters`;
    renderSuggestions();
    const now = performance.now();
    if (els.bufferLive && now - lastLiveAnnounce > 900) {
      lastLiveAnnounce = now;
      els.bufferLive.textContent = els.textBuffer.value;
    }
  };

  const doAction = (action) => {
    if (action === "speak") {
      if (els.sheetSpeechChk && !els.sheetSpeechChk.checked) {
        showSnackbar("Speech is turned off in Settings");
        return;
      }
      const txt = els.textBuffer.value.trim();
      if (!txt) return;
      if (!("speechSynthesis" in window)) {
        els.sbSpeech.textContent = "SPEECH: UNSUPPORTED";
        showError("Web Speech API is not supported in this browser.");
        return;
      }
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(new SpeechSynthesisUtterance(txt));
      showSnackbar("Speaking text");
      return;
    }
    if (action === "copy") {
      if (navigator.clipboard && els.textBuffer.value) {
        navigator.clipboard.writeText(els.textBuffer.value)
          .then(() => showSnackbar("Copied to clipboard"))
          .catch(() => showSnackbar("Copy failed"));
      }
      return;
    }
    els.textBuffer.value = applyBufferAction(els.textBuffer.value, action);
    if (action === "clear") showSnackbar("Text cleared");
    updateBufferStats();
  };

  const syncCheckbox = (a, b) => {
    if (!a || !b) return;
    a.addEventListener("change", () => { b.checked = a.checked; });
    b.addEventListener("change", () => { a.checked = b.checked; });
  };
  syncCheckbox(els.mirrorChk, els.sheetMirrorChk);
  syncCheckbox(els.autospaceChk, els.sheetAutospaceChk);
  els.textBuffer.addEventListener("input", updateBufferStats);

  els.spaceBtn.addEventListener("click", () => doAction("space"));
  els.bkspBtn.addEventListener("click", () => doAction("backspace"));
  els.speakBtn.addEventListener("click", () => doAction("speak"));
  els.copyBtn.addEventListener("click", () => doAction("copy"));
  els.clearBtn.addEventListener("click", () => doAction("clear"));
  els.pauseBtn.addEventListener("click", () => {
    paused = !paused;
    els.pauseBtn.textContent = paused ? "Resume" : "Pause";
    els.sbCam.textContent = paused ? "CAM: PAUSED" : "CAM: LIVE";
  });

  document.addEventListener("keydown", (e) => {
    const focused = document.activeElement === els.textBuffer;
    const action = handleShortcutKey(e.key, focused);
    if (!action) return;
    e.preventDefault();
    doAction(action);
  });

  if (!("speechSynthesis" in window)) {
    els.sbSpeech.textContent = "SPEECH: UNSUPPORTED";
  }

  async function startCamera() {
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
    }
    const constraints = devices[deviceIdx]
      ? { video: { deviceId: { exact: devices[deviceIdx].deviceId } } }
      : { video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } } };
    stream = await navigator.mediaDevices.getUserMedia(constraints);
    els.video.srcObject = stream;
    await els.video.play();
    const allDevices = await navigator.mediaDevices.enumerateDevices();
    devices = allDevices.filter((d) => d.kind === "videoinput");
    els.switchCamBtn.classList.toggle("hidden", devices.length <= 1);
    els.sbCam.textContent = "CAM: LIVE";
  }

  els.switchCamBtn.addEventListener("click", async () => {
    if (devices.length <= 1) return;
    deviceIdx = (deviceIdx + 1) % devices.length;
    await startCamera();
  });

  async function boot() {
    hideError();
    if (!isSecureCameraContext(window.isSecureContext, window.location.hostname)) {
      els.sbCam.textContent = "CAM: ERROR";
      showError(formatErrorMessage("INSECURE_CONTEXT"));
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || typeof WebAssembly !== "object") {
      els.sbCam.textContent = "CAM: ERROR";
      showError(formatErrorMessage("UNSUPPORTED_RUNTIME"));
      return;
    }

    try {
      setCameraState({
        visible: true,
        icon: "◎",
        title: "Loading sign model…",
        desc: "Preparing on-device recognition. Video stays on your device.",
        loading: true,
      });
      classifier = await loadClassifier("./model/model.json");
      els.sbModel.textContent = "MODEL: READY";
    } catch (err) {
      els.sbModel.textContent = "MODEL: ERROR";
      const msg = formatErrorMessage("MODEL_FAILED", err.message);
      setCameraState({ visible: true, icon: "⚠", title: "Model failed to load", desc: msg, showRetry: true });
      showError(msg);
      return;
    }

    try {
      const vision = await import(`${MEDIAPIPE_CDN}/vision_bundle.mjs`);
      const fileset = await vision.FilesetResolver.forVisionTasks(`${MEDIAPIPE_CDN}/wasm`);
      try {
        handLandmarker = await vision.HandLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: "./model/hand_landmarker.task", delegate: "GPU" },
          runningMode: "VIDEO",
          numHands: NUM_HANDS,
        });
      } catch {
        handLandmarker = await vision.HandLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: "./model/hand_landmarker.task", delegate: "CPU" },
          runningMode: "VIDEO",
          numHands: NUM_HANDS,
        });
      }
    } catch (err) {
      els.sbModel.textContent = "MEDIAPIPE: ERROR";
      const msg = formatErrorMessage("MEDIAPIPE_FAILED", err.message);
      setCameraState({ visible: true, icon: "⚠", title: "Hand tracker unavailable", desc: msg, showRetry: true });
      showError(msg);
      return;
    }

    try {
      setCameraState({
        visible: true,
        icon: "◎",
        title: "Requesting camera access…",
        desc: "Allow your browser to use the webcam to start recognising signs.",
        loading: true,
      });
      await startCamera();
      setCameraState({ visible: false });
    } catch (err) {
      els.sbCam.textContent = "CAM: ERROR";
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        const msg = formatErrorMessage("PERMISSION_DENIED");
        setCameraState({ visible: true, icon: "🔒", title: "Camera permission denied", desc: msg, showRetry: true });
        showError(msg);
      } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
        const msg = formatErrorMessage("NO_CAMERA");
        setCameraState({ visible: true, icon: "📷", title: "No camera detected", desc: msg, showRetry: true });
        showError(msg);
      } else {
        const msg = formatErrorMessage("DEFAULT", err.message);
        setCameraState({ visible: true, icon: "⚠", title: "Camera error", desc: msg, showRetry: true });
        showError(msg);
      }
      return;
    }

    const ctx = els.canvas.getContext("2d");

    const processFrame = (nowMs) => {
      if (!paused && els.video.readyState >= 2) {
        const dt = (nowMs - lastFrameTime) / 1000;
        lastFrameTime = nowMs;
        if (dt > 0) emaFps = emaFps === 0 ? 1 / dt : 0.85 * emaFps + 0.15 / dt;
        const fpsText = `FPS: ${Math.round(emaFps)}`;
        els.fpsBadge.textContent = fpsText;
        els.sbFps.textContent = fpsText;

        const w = els.video.videoWidth || 640;
        const h = els.video.videoHeight || 480;
        if (els.canvas.width !== w || els.canvas.height !== h) {
          els.canvas.width = w;
          els.canvas.height = h;
        }
        const mirror = els.mirrorChk.checked;
        els.video.style.transform = mirror ? "scaleX(-1)" : "none";

        ctx.clearRect(0, 0, w, h);
        const res = handLandmarker.detectForVideo(els.video, nowMs);
        const handCount = res.landmarks ? res.landmarks.length : 0;
        const handPresent = handCount > 0;
        const handLabel = getHandCountLabel(handCount);
        els.noHand.classList.toggle("hidden", handPresent);
        els.handBadge.textContent = handLabel.badge;
        els.handBadge.className = handLabel.cls;
        els.sbHand.textContent = handLabel.status;

        let predChar = null;
        let predConf = 0;
        let top3 = [];

        if (handPresent) {
          lastHandTime = nowMs;
          autoSpaced = false;
          const lm = res.landmarks[0];
          const [featW, featH] = getInferenceDimensions(w, h);
          const feats = extractBiomechanicalFeatures(lm, featW, featH, false, featureBuf);
          const pred = classifier.predict(feats);
          predChar = pred.char;
          predConf = pred.conf;
          top3 = pred.top3;
          for (let hIdx = 0; hIdx < res.landmarks.length; hIdx++) {
            drawSkeleton(ctx, res.landmarks[hIdx], w, h, mirror, predConf);
          }
        } else if (
          els.autospaceChk.checked &&
          els.textBuffer.value &&
          !autoSpaced &&
          nowMs - lastHandTime >= 1400
        ) {
          doAction("space");
          autoSpaced = true;
        }

        const tier = formatConfidenceTier(predConf, handPresent);
        if (els.confTier) {
          els.confTier.textContent = tier.label;
          els.confTier.className = tier.cls;
        }
        const deb = debouncer.update(predChar, predConf, handPresent, 9, 0.55, 1.0);
        els.letterDisplay.textContent = deb.displayChar || "?";
        els.confLabel.textContent = predConf > 0.02 ? `${Math.round(predConf * 100)} %` : "-- %";
        els.confBar.style.width = `${Math.round(predConf * 100)}%`;
        els.holdBar.style.width = `${Math.round(deb.progress * 100)}%`;
        els.hintLabel.textContent = deb.note;

        const rows = els.top3List.children;
        for (let i = 0; i < 3; i++) {
          const [c, p] = top3[i] || ["--", 0];
          rows[i].children[0].textContent = `#${i + 1} ${c}`;
          rows[i].children[1].firstElementChild.style.width = `${Math.round(p * 100)}%`;
          rows[i].children[2].textContent = `${Math.round(p * 100)}%`;
        }

        if (deb.committedChar) {
          els.textBuffer.value = applyBufferAction(els.textBuffer.value, "append", deb.committedChar);
          updateBufferStats();
          els.letterDisplay.classList.remove("is-committed");
          void els.letterDisplay.offsetWidth;
          els.letterDisplay.classList.add("is-committed");
        }
      }

      if ("requestVideoFrameCallback" in els.video) {
        els.video.requestVideoFrameCallback(() => requestAnimationFrame(processFrame));
      } else {
        requestAnimationFrame(processFrame);
      }
    };

    requestAnimationFrame(processFrame);
  }

  els.retryBtn.addEventListener("click", boot);
  els.stateActionBtn?.addEventListener("click", boot);
  boot();
}

export function getStoredTheme() {
  try {
    return localStorage.getItem("sls-theme");
  } catch {
    return null;
  }
}

export function applyTheme(theme) {
  if (typeof document === "undefined") return;
  if (theme === "light" || theme === "dark") {
    document.documentElement.setAttribute("data-theme", theme);
  } else {
    document.documentElement.removeAttribute("data-theme");
  }
  try {
    if (theme) localStorage.setItem("sls-theme", theme);
  } catch {
    // ignore storage errors
  }
}

function initLandingChrome() {
  const saved = getStoredTheme();
  if (saved) applyTheme(saved);

  const toggleTheme = () => {
    const cur = document.documentElement.getAttribute("data-theme");
    const prefersDark = window.matchMedia?.("(prefers-color-scheme: dark)").matches;
    const isDark = cur ? cur === "dark" : prefersDark;
    applyTheme(isDark ? "light" : "dark");
  };

  document.getElementById("theme-toggle")?.addEventListener("click", toggleTheme);
  document.getElementById("sheet-theme-btn")?.addEventListener("click", toggleTheme);

  const startBtn = document.getElementById("start-camera-btn");
  startBtn?.addEventListener("click", () => {
    document.getElementById("live-studio")?.scrollIntoView({ behavior: "smooth" });
  });

  const sheet = document.getElementById("settings-sheet");
  const openSheet = () => sheet?.classList.remove("hidden");
  const closeSheet = () => sheet?.classList.add("hidden");
  document.getElementById("settings-btn")?.addEventListener("click", openSheet);
  document.getElementById("settings-close-btn")?.addEventListener("click", closeSheet);
  sheet?.addEventListener("click", (e) => {
    if (e.target === sheet) closeSheet();
  });

  const guideGrid = document.getElementById("guide-grid");
  if (guideGrid && guideGrid.children.length === 0) {
    for (const [letter, hint] of Object.entries(ASL_HINTS)) {
      const card = document.createElement("div");
      card.className = "guide-card";
      const strong = document.createElement("span");
      strong.className = "guide-letter";
      strong.textContent = letter;
      const desc = document.createElement("span");
      desc.className = "guide-hint";
      desc.textContent = hint;
      card.append(strong, desc);
      guideGrid.appendChild(card);
    }
  }
}

if (typeof document !== "undefined") {
  initLandingChrome();
  initApp();
}
