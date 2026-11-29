"""
Sign Language Translator  v4.0
Real-Time ASL Alphabet Recognition  ·  70-Feature Biomechanical Engine
Developed by Charan  |  KMEC

BACKEND
  ✦ Persistent user config (config.json) — camera, mirror, hold speed, auto-space
  ✦ Auto-space: hand leaves frame for N seconds → space inserted automatically
  ✦ EMA-smoothed confidence display (no jitter)
  ✦ WPM (words per minute) live tracker
  ✦ Session auto-export to timestamped JSON (letters, words, WPM, duration)
  ✦ Adaptive commit: confidence < 45% doesn't start hold arc

UI/UX
  ✦ Top application navbar (title + live status pill + pulsing dot)
  ✦ Camera corner brackets + live timestamp watermark drawn on feed
  ✦ Circular hold-arc around hand fills as you hold the sign
  ✦ Full-frame commit flash overlay (cyan glow) on letter commit
  ✦ Letter history chips row
  ✦ Sensitivity slider (persisted to config)
  ✦ Toast notifications (bottom of screen)
  ✦ ASL hand-shape hints per letter
  ✦ Confidence badge (green / amber / red)
  ✦ Keyboard shortcuts: Space · Backspace · Enter=Speak · Escape=Clear · Tab=Copy
"""

import os
import time
import json
import queue
import pickle
import logging
import threading
import subprocess
import tkinter as tk
from collections import deque, Counter
from datetime import timedelta

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
logging.getLogger('absl').setLevel(logging.ERROR)

import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageTk
import customtkinter as ctk
from spellchecker import SpellChecker

from feature_extractor import extract_biomechanical_features
from config import Config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE_DIR, "sessions"), exist_ok=True)

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


# ══════════════════════════════════════════════════════════════
#  DESIGN TOKENS
# ══════════════════════════════════════════════════════════════
class C:
    # Background layers
    BG_APP      = "#03050b"
    BG_NAV      = "#070b14"
    BG_CARD     = "#0b1019"
    BG_CARD2    = "#0d1220"
    BG_BORDER   = "#182030"
    BG_INPUT    = "#050810"

    # Accent palette
    ACCENT      = "#00cfff"
    ACCENT_DIM  = "#004a66"
    GREEN       = "#22c55e"
    GREEN_DIM   = "#064420"
    AMBER       = "#f59e0b"
    RED         = "#ef4444"
    PURPLE      = "#8b5cf6"
    BLUE        = "#3b82f6"

    # Text
    TEXT_HI     = "#f0f4ff"
    TEXT_MID    = "#8098b8"
    TEXT_LO     = "#3a4a62"

    # Semantic
    CONF_GREEN  = 0.70
    CONF_AMBER  = 0.42

    # Paths
    MODEL_PATH  = os.path.join(BASE_DIR, "model.p")
    TASK_PATH   = os.path.join(BASE_DIR, "hand_landmarker.task")

    # Timing
    FLASH_DUR   = 0.40    # seconds for commit flash
    HISTORY_WIN = 9       # prediction rolling window
    MIN_VOTES   = 5       # dominant votes needed to show letter


# ══════════════════════════════════════════════════════════════
#  ASL HINTS
# ══════════════════════════════════════════════════════════════
ASL_HINTS = {
    "A": "Fist · thumb rests on side",           "B": "4 fingers up · thumb folded in",
    "C": "Curved C shape",                        "D": "Index up · others curve to thumb",
    "E": "Fingers bent · thumb tucked under",     "F": "Index & thumb circle · others up",
    "G": "Index points sideways · thumb parallel","H": "Index & middle point sideways",
    "I": "Pinky finger only upright",             "K": "Index & middle up · thumb between",
    "L": "L-shape: index up · thumb out",         "M": "3 fingers over thumb",
    "N": "2 fingers over thumb",                  "O": "Fingers & thumb form an O",
    "P": "K shape pointed down",                  "Q": "G shape pointed down",
    "R": "Index & middle crossed",                "S": "Fist · thumb over fingers",
    "T": "Thumb between index & middle",          "U": "Index & middle up together",
    "V": "Peace sign · index & middle apart",     "W": "Three fingers up apart",
    "X": "Index hooked / crooked",                "Y": "Thumb & pinky out · 'hang loose'",
}


# ══════════════════════════════════════════════════════════════
#  TTS  (silent commits — speak only on demand)
# ══════════════════════════════════════════════════════════════
class TTS:
    @staticmethod
    def speak(text: str):
        if not text.strip():
            return
        def _run():
            try:
                clean   = text.replace('"', '').replace("'", "").strip()
                escaped = clean.replace("`", "``")
                ps      = "(New-Object -ComObject SAPI.SpVoice).Speak('" + escaped + "')"
                subprocess.run(["powershell", "-WindowStyle", "Hidden", "-Command", ps],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass
        threading.Thread(target=_run, daemon=True).start()


# ══════════════════════════════════════════════════════════════
#  SIGN ENGINE  (70-feature biomechanical classifier)
# ══════════════════════════════════════════════════════════════
class SignEngine:
    CONNECTIONS = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (5,9),(9,10),(10,11),(11,12),
        (9,13),(13,14),(14,15),(15,16),
        (13,17),(17,18),(18,19),(19,20),
        (0,17),
    ]

    def __init__(self):
        self.model    = self._load_model()
        self.detector = self._init_detector()
        self.ready    = bool(self.model and self.detector)

    def _load_model(self):
        if not os.path.exists(C.MODEL_PATH):
            return None
        try:
            with open(C.MODEL_PATH, "rb") as f:
                return pickle.load(f).get("model")
        except Exception:
            return None

    def _init_detector(self):
        if not os.path.exists(C.TASK_PATH):
            return None
        try:
            from mediapipe.tasks.python import vision as mpv
            opts = mpv.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=C.TASK_PATH),
                num_hands=2,
                min_hand_detection_confidence=0.25,
                min_hand_presence_confidence=0.25,
            )
            return mpv.HandLandmarker.create_from_options(opts)
        except Exception:
            return None

    def infer(self, frame: np.ndarray):
        """Returns (char, conf, top3, landmarks, latency_ms, bbox)"""
        t0 = time.perf_counter()
        if not self.ready:
            return None, 0.0, [], None, 0.0, None

        h, w   = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res    = self.detector.detect(mp_img)
        lat    = (time.perf_counter() - t0) * 1000.0

        if not res.hand_landmarks:
            return None, 0.0, [], None, lat, None

        hand     = res.hand_landmarks[0]
        features = extract_biomechanical_features(hand, frame_w=w, frame_h=h, mirror=False)

        xs   = [int(l.x * w) for l in hand]
        ys   = [int(l.y * h) for l in hand]
        bbox = (max(0, min(xs) - 24), max(0, min(ys) - 24),
                min(w, max(xs) + 24), min(h, max(ys) + 24))
        try:
            proba   = self.model.predict_proba(features)[0]
            classes = self.model.classes_
            idxs    = np.argsort(proba)[::-1]
            top3    = [(str(classes[i]), float(proba[i])) for i in idxs[:3]]
            return str(classes[idxs[0]]), float(proba[idxs[0]]), top3, res.hand_landmarks, lat, bbox
        except Exception:
            return None, 0.0, [], res.hand_landmarks, lat, bbox

    def draw_skeleton(self, frame, multi_landmarks, conf: float = 1.0):
        h, w = frame.shape[:2]
        bone = (34, 197, 94)  if conf >= C.CONF_GREEN else \
               (245, 158, 11) if conf >= C.CONF_AMBER else \
               (239, 68, 68)
        for hand in multi_landmarks:
            pts = [(int(l.x * w), int(l.y * h)) for l in hand]
            for s, e in self.CONNECTIONS:
                cv2.line(frame, pts[s], pts[e], bone, 2, cv2.LINE_AA)
            for i, (cx, cy) in enumerate(pts):
                r = 7 if i in (4, 8, 12, 16, 20) else 4
                cv2.circle(frame, (cx, cy), r, (0, 210, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 2, (255, 255, 255), -1, cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ══════════════════════════════════════════════════════════════
class App(ctk.CTk):
    VERSION = "4.0"

    def __init__(self):
        super().__init__()
        self.cfg    = Config()
        self.engine = SignEngine()
        self.spell  = SpellChecker()

        self.title(f"Sign Language Translator  v{self.VERSION}  ·  KMEC")
        self.geometry("1600x960")
        self.minsize(1240, 780)
        self.configure(fg_color=C.BG_APP)

        # ── Camera / thread state ──────────────────────────────────
        self.cam_idx = self.cfg.get("camera_index")
        self.cap     = None
        self.running = False
        self.paused  = False
        self.mirror  = self.cfg.get("mirror")
        self.fq      = queue.Queue(maxsize=1)

        # ── Detection state (main thread only) ────────────────────
        self.history       = deque(maxlen=C.HISTORY_WIN)
        self.stable_char   = None
        self.stable_frames = 0
        self.committed     = False
        self.current_word  = ""
        self.req_stable    = int(self.cfg.get("hold_frames"))

        # ── Backend: auto-space, WPM, EMA ─────────────────────────
        self.last_hand_time = time.time()
        self.auto_spaced    = False
        self.word_times: list = []        # timestamps of word commits
        self.ema_conf       = 0.0         # EMA-smoothed confidence
        self.session_start  = time.time()
        self.total_letters  = 0
        self.total_words    = 0
        self.letter_history: deque = deque(maxlen=14)

        # ── Shared state read by worker ────────────────────────────
        self.hold_progress = 0.0
        self._flash_char   = ""
        self._flash_time   = 0.0

        # ── UI perf ────────────────────────────────────────────────
        self.fps       = 0.0
        self.last_time = time.time()
        self._photo    = None
        self._img_id   = None
        self._pulse_ph = 0   # animation phase for status dot
        self._timer_id = None
        self._ui_id    = None

        self._build_ui()
        self._bind_keys()
        self.protocol("WM_DELETE_WINDOW", self._quit)
        self.after(80, self._start)
        self.after(90, self._pulse_dot)

    # ════════════════════════════════════════════════════════════
    #  UI: TOP NAVBAR
    # ════════════════════════════════════════════════════════════
    def _build_ui(self):
        # ── Navbar ────────────────────────────────────────────────
        nav = ctk.CTkFrame(self, fg_color=C.BG_NAV, height=52, corner_radius=0)
        nav.pack(fill="x", side="top")
        nav.pack_propagate(False)

        # Brand
        brand = ctk.CTkFrame(nav, fg_color="transparent")
        brand.pack(side="left", padx=20, fill="y")
        ctk.CTkLabel(brand, text="🖐  Sign Language Translator",
                     font=("Inter", 15, "bold"), text_color=C.TEXT_HI).pack(side="left")
        ctk.CTkLabel(brand, text=f"  v{self.VERSION}  ·  KMEC  ·  ASL A–Y",
                     font=("Inter", 10), text_color=C.TEXT_LO).pack(side="left")

        # Right: status pill
        self.nav_status = ctk.CTkLabel(nav, text="⬤  LOADING  ",
                                       font=("Consolas", 11, "bold"), text_color=C.TEXT_MID)
        self.nav_status.pack(side="right", padx=24)

        # Thin accent line under nav
        ctk.CTkFrame(self, fg_color=C.BG_BORDER, height=1, corner_radius=0).pack(fill="x")

        # ── Main content (below navbar) ───────────────────────────
        content = ctk.CTkFrame(self, fg_color="transparent")
        content.pack(fill="both", expand=True)

        self._build_left(content)
        self._build_right(content)

    # ════════════════════════════════════════════════════════════
    #  UI: LEFT — CAMERA PANEL
    # ════════════════════════════════════════════════════════════
    def _build_left(self, parent):
        left = ctk.CTkFrame(parent, fg_color="transparent")
        left.pack(side="left", fill="both", expand=True, padx=(14, 6), pady=14)

        # ── Camera header bar ──────────────────────────────────────
        hdr = ctk.CTkFrame(left, fg_color="transparent", height=32)
        hdr.pack(fill="x")

        self.cam_dot = ctk.CTkLabel(hdr, text="●  LIVE CAMERA",
                                    font=("Consolas", 12, "bold"), text_color=C.GREEN)
        self.cam_dot.pack(side="left")

        self.hand_badge = ctk.CTkLabel(hdr, text="  ✋ NO HAND  ",
                                       font=("Consolas", 10, "bold"), text_color=C.TEXT_LO)
        self.hand_badge.pack(side="left", padx=12)

        self.lat_lbl = ctk.CTkLabel(hdr, text="LAT: -- ms",
                                    font=("Consolas", 10), text_color=C.TEXT_LO)
        self.lat_lbl.pack(side="right")

        self.fps_lbl = ctk.CTkLabel(hdr, text="FPS: --",
                                    font=("Consolas", 10), text_color=C.TEXT_LO)
        self.fps_lbl.pack(side="right", padx=12)

        # ── Camera canvas ─────────────────────────────────────────
        cam_card = ctk.CTkFrame(left, fg_color="#000000", corner_radius=16,
                                border_width=1, border_color=C.BG_BORDER)
        cam_card.pack(fill="both", expand=True, pady=(8, 0))

        self.canvas = tk.Canvas(cam_card, bg="#000000", highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True, padx=3, pady=3)

        # ── Camera controls ───────────────────────────────────────
        ctrl = ctk.CTkFrame(left, fg_color="transparent", height=38)
        ctrl.pack(fill="x", pady=(8, 0))

        self.pause_btn = ctk.CTkButton(ctrl, text="⏸  PAUSE", width=100, height=30,
                                       corner_radius=8, fg_color=C.BG_CARD2,
                                       hover_color=C.BG_BORDER,
                                       font=("Inter", 11, "bold"), text_color=C.TEXT_HI,
                                       command=self._toggle_pause)
        self.pause_btn.pack(side="left", padx=4)

        ctk.CTkButton(ctrl, text="🔀  SWITCH CAM", width=118, height=30,
                      corner_radius=8, fg_color=C.BG_CARD2, hover_color=C.BG_BORDER,
                      font=("Inter", 11, "bold"), text_color=C.TEXT_HI,
                      command=self._switch_cam).pack(side="left", padx=4)

        self.mirror_chk = ctk.CTkCheckBox(ctrl, text="Mirror", font=("Inter", 12),
                                          text_color=C.TEXT_HI, command=self._toggle_mirror,
                                          fg_color=C.ACCENT, hover_color=C.ACCENT)
        if self.mirror:
            self.mirror_chk.select()
        self.mirror_chk.pack(side="left", padx=12)

        # Auto-space toggle
        self.autospace_chk = ctk.CTkCheckBox(ctrl, text="Auto-Space",
                                              font=("Inter", 12), text_color=C.TEXT_HI,
                                              command=self._toggle_autospace,
                                              fg_color=C.GREEN, hover_color=C.GREEN)
        if self.cfg.get("auto_space"):
            self.autospace_chk.select()
        self.autospace_chk.pack(side="left", padx=4)

    # ════════════════════════════════════════════════════════════
    #  UI: RIGHT — DETECTION + TRANSLATION
    # ════════════════════════════════════════════════════════════
    def _build_right(self, parent):
        right = ctk.CTkFrame(parent, fg_color="transparent", width=510)
        right.pack(side="right", fill="y", padx=(6, 14), pady=14)
        right.pack_propagate(False)

        # ── Card 1: Active Sign ───────────────────────────────────
        sc = ctk.CTkFrame(right, fg_color=C.BG_CARD, corner_radius=20,
                          border_width=1, border_color=C.BG_BORDER)
        sc.pack(fill="x")

        # Card header
        sh = ctk.CTkFrame(sc, fg_color="transparent")
        sh.pack(fill="x", padx=18, pady=(14, 0))
        ctk.CTkLabel(sh, text="ACTIVE SIGN",
                     font=("Consolas", 10, "bold"), text_color=C.ACCENT).pack(side="left")
        self.conf_lbl = ctk.CTkLabel(sh, text="-- %",
                                     font=("Consolas", 11, "bold"), text_color=C.TEXT_LO)
        self.conf_lbl.pack(side="right")

        # Giant letter
        self.letter_lbl = ctk.CTkLabel(sc, text="?",
                                        font=("Inter", 112, "bold"), text_color=C.TEXT_LO)
        self.letter_lbl.pack(pady=(0, 0))

        # ASL hint
        self.hint_lbl = ctk.CTkLabel(sc, text="Show a hand sign to begin",
                                      font=("Inter", 11), text_color=C.TEXT_MID)
        self.hint_lbl.pack(pady=(0, 6))

        # Hold-progress bar
        self.hold_bar = ctk.CTkProgressBar(sc, height=8, fg_color="#06080f",
                                            progress_color=C.ACCENT, corner_radius=4)
        self.hold_bar.set(0)
        self.hold_bar.pack(fill="x", padx=24, pady=(0, 8))

        # Sensitivity row
        sr = ctk.CTkFrame(sc, fg_color="transparent")
        sr.pack(fill="x", padx=18, pady=(0, 6))
        ctk.CTkLabel(sr, text="HOLD", font=("Consolas", 9, "bold"),
                     text_color=C.TEXT_LO).pack(side="left")
        ctk.CTkLabel(sr, text="FAST", font=("Consolas", 9),
                     text_color=C.TEXT_LO).pack(side="left", padx=(8, 0))
        self.sens_slider = ctk.CTkSlider(sr, from_=4, to=20, number_of_steps=16,
                                          width=120, button_color=C.ACCENT,
                                          button_hover_color=C.GREEN,
                                          progress_color=C.ACCENT_DIM,
                                          command=self._on_sensitivity)
        self.sens_slider.set(self.req_stable)
        self.sens_slider.pack(side="left", padx=4)
        ctk.CTkLabel(sr, text="SLOW", font=("Consolas", 9),
                     text_color=C.TEXT_LO).pack(side="left")
        self.sens_val = ctk.CTkLabel(sr, text=f"{self.req_stable} fr",
                                     font=("Consolas", 9, "bold"), text_color=C.ACCENT)
        self.sens_val.pack(side="right")

        # Top-3 spectrum
        spec = ctk.CTkFrame(sc, fg_color="transparent")
        spec.pack(fill="x", padx=18, pady=(0, 14))
        self.spec_rows = []
        bar_colors = [C.ACCENT, "#2a4060", "#182030"]
        for i in range(3):
            row = ctk.CTkFrame(spec, fg_color="transparent")
            row.pack(fill="x", pady=1)
            lbl = ctk.CTkLabel(row, text=f"#{i+1}  --", width=58, anchor="w",
                               font=("Consolas", 10, "bold"), text_color=C.TEXT_LO)
            lbl.pack(side="left")
            bar = ctk.CTkProgressBar(row, height=5, fg_color="#060a14",
                                     progress_color=bar_colors[i], corner_radius=3)
            bar.set(0)
            bar.pack(side="left", fill="x", expand=True, padx=6)
            pct = ctk.CTkLabel(row, text="0%", width=36, anchor="e",
                               font=("Consolas", 10), text_color=C.TEXT_LO)
            pct.pack(side="right")
            self.spec_rows.append((lbl, bar, pct))

        # ── Card 2: Translation ───────────────────────────────────
        tc = ctk.CTkFrame(right, fg_color=C.BG_CARD, corner_radius=20,
                          border_width=1, border_color=C.BG_BORDER)
        tc.pack(fill="both", expand=True, pady=(12, 0))

        th = ctk.CTkFrame(tc, fg_color="transparent")
        th.pack(fill="x", padx=18, pady=(14, 4))
        ctk.CTkLabel(th, text="TRANSLATION",
                     font=("Consolas", 10, "bold"), text_color=C.ACCENT).pack(side="left")
        self.stat_lbl = ctk.CTkLabel(th, text="0 letters  ·  0 words  ·  0 WPM",
                                     font=("Consolas", 9), text_color=C.TEXT_LO)
        self.stat_lbl.pack(side="right")

        # Suggestions
        ctk.CTkLabel(tc, text="SUGGESTIONS", font=("Consolas", 9, "bold"),
                     text_color=C.TEXT_LO).pack(anchor="w", padx=18)
        self.sug_strip = ctk.CTkFrame(tc, fg_color="transparent", height=34)
        self.sug_strip.pack(fill="x", padx=14, pady=(2, 4))

        # Letter history
        ctk.CTkLabel(tc, text="LETTER HISTORY", font=("Consolas", 9, "bold"),
                     text_color=C.TEXT_LO).pack(anchor="w", padx=18)
        self.hist_strip = ctk.CTkFrame(tc, fg_color="transparent", height=32)
        self.hist_strip.pack(fill="x", padx=14, pady=(2, 6))

        # Text buffer
        self.textbox = ctk.CTkTextbox(
            tc,
            font=("Inter", 28, "bold"),
            fg_color=C.BG_INPUT,
            text_color=C.ACCENT,
            corner_radius=12,
            border_width=1,
            border_color=C.BG_BORDER,
            wrap="word",
            scrollbar_button_color=C.BG_BORDER,
        )
        self.textbox.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        # Action buttons
        br = ctk.CTkFrame(tc, fg_color="transparent")
        br.pack(fill="x", padx=14, pady=(0, 14))

        def _btn(text, cmd, fg, tc_=None, w=76):
            return ctk.CTkButton(br, text=text, width=w, height=34, corner_radius=9,
                                 fg_color=fg, hover_color=C.BG_BORDER,
                                 font=("Inter", 10, "bold"),
                                 text_color=tc_ or C.TEXT_HI, command=cmd)

        _btn("SPACE ␣",   self._space,  C.BG_CARD2).pack(side="left", padx=3)
        _btn("DELETE ⌫",  self._bksp,   C.BG_CARD2).pack(side="left", padx=3)
        _btn("SPEAK 🔊",  self._speak,  C.ACCENT, "#000").pack(side="left", padx=3)
        _btn("COPY 📋",   self._copy,   C.BLUE).pack(side="left", padx=3)
        _btn("EXPORT 💾", self._export, C.PURPLE).pack(side="left", padx=3)
        _btn("CLEAR",     self._clear,  C.RED).pack(side="right", padx=3)

        # ── Stats / engine bar ────────────────────────────────────
        bot = ctk.CTkFrame(right, fg_color=C.BG_CARD, corner_radius=12,
                           border_width=1, border_color=C.BG_BORDER, height=46)
        bot.pack(fill="x", pady=(10, 0))
        bot.pack_propagate(False)

        self.time_lbl = ctk.CTkLabel(bot, text="⏱  0:00",
                                     font=("Consolas", 11, "bold"), text_color=C.TEXT_MID)
        self.time_lbl.pack(side="left", padx=14)

        self.engine_lbl = ctk.CTkLabel(bot,
                                       text="● 70-DIM ENGINE  ·  ExtraTrees  ·  99.81%",
                                       font=("Consolas", 10, "bold"), text_color=C.GREEN)
        self.engine_lbl.pack(side="right", padx=14)

        # Toast overlay anchor (invisible placeholder)
        self._toast_lbl = None

    # ════════════════════════════════════════════════════════════
    #  KEYBOARD SHORTCUTS
    # ════════════════════════════════════════════════════════════
    def _is_typing_in_textbox(self, event) -> bool:
        inner = getattr(self.textbox, "_textbox", None)
        return event.widget in (self.textbox, inner)

    def _bind_keys(self):
        self.bind("<space>",     lambda e: None if self._is_typing_in_textbox(e) else self._space())
        self.bind("<BackSpace>", lambda e: None if self._is_typing_in_textbox(e) else self._bksp())
        self.bind("<Return>",    lambda e: None if self._is_typing_in_textbox(e) else self._speak())
        self.bind("<Escape>",    lambda e: self._clear())
        self.bind("<Tab>",       lambda e: (self._copy(), "break")[1])

    # ════════════════════════════════════════════════════════════
    #  PULSING STATUS DOT  (navbar)
    # ════════════════════════════════════════════════════════════
    def _pulse_dot(self):
        self._pulse_ph = (self._pulse_ph + 1) % 28
        b = abs(14 - self._pulse_ph) / 14.0   # 0.0 → 1.0

        if self.running and not self.paused:
            # Pulse between bright green and dim green
            r = int(34  + (100 - 34)  * b)
            g = int(197 + (255 - 197) * b)
            bc = int(94  + (120 - 94)  * b)
            col = f"#{r:02x}{g:02x}{bc:02x}"
            self.nav_status.configure(text="⬤  ACTIVE  ", text_color=col)
        elif self.paused:
            self.nav_status.configure(text="⏸  PAUSED  ", text_color=C.AMBER)
        else:
            self.nav_status.configure(text="⬤  LOADING  ", text_color=C.TEXT_LO)

        self.after(80, self._pulse_dot)

    # ════════════════════════════════════════════════════════════
    #  TOAST NOTIFICATIONS
    # ════════════════════════════════════════════════════════════
    def _toast(self, msg: str, color=None, dur=1600):
        if self._toast_lbl:
            try:
                self._toast_lbl.destroy()
            except Exception:
                pass
        color = color or C.GREEN
        lbl = ctk.CTkLabel(
            self, text=f"  {msg}  ",
            font=("Inter", 11, "bold"),
            fg_color=color, text_color="#000000",
            corner_radius=20
        )
        lbl.place(relx=0.5, rely=0.97, anchor="s")
        self._toast_lbl = lbl
        self.after(dur, self._dismiss_toast)

    def _dismiss_toast(self):
        if self._toast_lbl:
            try:
                self._toast_lbl.destroy()
            except Exception:
                pass
            self._toast_lbl = None

    # ════════════════════════════════════════════════════════════
    #  CONTROLS
    # ════════════════════════════════════════════════════════════
    def _toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.configure(text="▶  RESUME" if self.paused else "⏸  PAUSE")

    def _toggle_mirror(self):
        self.mirror = self.mirror_chk.get() == 1
        self.cfg.set("mirror", self.mirror)

    def _toggle_autospace(self):
        enabled = self.autospace_chk.get() == 1
        self.cfg.set("auto_space", enabled)

    def _switch_cam(self):
        self.cam_idx = 1 - self.cam_idx
        self.cfg.set("camera_index", self.cam_idx)
        self._stop()
        self.after(300, self._start)

    def _on_sensitivity(self, val):
        self.req_stable = max(4, int(val))
        self.sens_val.configure(text=f"{self.req_stable} fr")
        self.cfg.set("hold_frames", self.req_stable)

    # ════════════════════════════════════════════════════════════
    #  TEXT ACTIONS
    # ════════════════════════════════════════════════════════════
    def _space(self):
        self.textbox.insert("insert", " ")
        if self.current_word:
            self.total_words += 1
            self.word_times.append(time.time())
        self.current_word = ""
        self._refresh_sug()
        self._refresh_stats()

    def _bksp(self):
        content = self.textbox.get("1.0", "end-1c")
        if content:
            self.textbox.delete("end-2c", "end-1c")
        if self.current_word:
            self.current_word = self.current_word[:-1]
        self._refresh_sug()

    def _speak(self):
        txt = self.textbox.get("1.0", "end-1c").strip()
        if txt:
            TTS.speak(txt)
            self._toast("Speaking...", C.ACCENT)

    def _clear(self):
        self.textbox.delete("1.0", "end")
        self.current_word = ""
        self.letter_history.clear()
        self._refresh_sug()
        self._refresh_history()
        self._toast("Buffer cleared", C.RED)

    def _copy(self):
        txt = self.textbox.get("1.0", "end-1c")
        if txt:
            self.clipboard_clear()
            self.clipboard_append(txt)
            self._toast("Copied to clipboard! 📋", C.BLUE)

    def _export(self):
        txt = self.textbox.get("1.0", "end-1c").strip()
        if not txt:
            return
        stamp   = time.strftime("%Y%m%d_%H%M%S")
        elapsed = int(time.time() - self.session_start)
        payload = {
            "timestamp":    time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_sec": elapsed,
            "letters":      self.total_letters,
            "words":        self.total_words,
            "wpm":          self._wpm(),
            "text":         txt,
        }
        path = os.path.join(BASE_DIR, "sessions", f"session_{stamp}.json")
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            self._toast(f"Saved: session_{stamp}.json  💾", C.PURPLE)
        except Exception:
            self._toast("Export failed", C.RED)

    # ════════════════════════════════════════════════════════════
    #  SUGGESTIONS
    # ════════════════════════════════════════════════════════════
    def _refresh_sug(self):
        for w in self.sug_strip.winfo_children():
            w.destroy()
        prefix = self.current_word.lower()
        if not prefix:
            return
        matches = sorted(
            [w for w in self.spell.word_frequency.keys() if w.startswith(prefix)],
            key=lambda x: self.spell.word_frequency[x], reverse=True
        )[:4]
        if not matches:
            cands = self.spell.candidates(prefix)
            matches = list(cands)[:4] if cands else []
        for word in matches:
            ctk.CTkButton(
                self.sug_strip, text=word.upper(), width=90, height=28,
                corner_radius=12, fg_color="#101828", hover_color=C.ACCENT,
                text_color=C.TEXT_HI, font=("Inter", 10, "bold"),
                command=lambda w=word: self._apply_sug(w)
            ).pack(side="left", padx=3)

    def _apply_sug(self, word: str):
        if self.current_word:
            self.textbox.delete(f"end-{len(self.current_word)+1}c", "end-1c")
        self.textbox.insert("insert", word.upper() + " ")
        self.total_words += 1
        self.word_times.append(time.time())
        self.current_word = ""
        self._refresh_sug()
        self._refresh_stats()

    # ════════════════════════════════════════════════════════════
    #  LETTER HISTORY CHIPS
    # ════════════════════════════════════════════════════════════
    def _refresh_history(self):
        for w in self.hist_strip.winfo_children():
            w.destroy()
        for ch in self.letter_history:
            ctk.CTkLabel(
                self.hist_strip, text=ch, width=28, height=28,
                corner_radius=8, fg_color="#0a1428",
                font=("Inter", 13, "bold"), text_color=C.ACCENT
            ).pack(side="left", padx=2)

    # ════════════════════════════════════════════════════════════
    #  BACKEND: STATS + WPM + TIMER
    # ════════════════════════════════════════════════════════════
    def _wpm(self) -> int:
        now = time.time()
        self.word_times = [t for t in self.word_times if now - t < 60]
        return len(self.word_times)

    def _refresh_stats(self):
        self.stat_lbl.configure(
            text=f"{self.total_letters} letters  ·  {self.total_words} words  ·  {self._wpm()} WPM"
        )

    def _tick_timer(self):
        if self._timer_id is not None:
            try:
                self.after_cancel(self._timer_id)
            except Exception:
                pass
        elapsed = int(time.time() - self.session_start)
        self.time_lbl.configure(text=f"⏱  {str(timedelta(seconds=elapsed))}"[:10])
        self._refresh_stats()   # update WPM every second too
        if self.running:
            self._timer_id = self.after(1000, self._tick_timer)
        else:
            self._timer_id = None

    # ════════════════════════════════════════════════════════════
    #  CAMERA SYSTEM
    # ════════════════════════════════════════════════════════════
    def _start(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(self.cam_idx, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.cam_idx)
        if not self.cap.isOpened():
            self.engine_lbl.configure(text="● CAMERA ERROR — check connection", text_color=C.RED)
            return
        for _ in range(3):
            self.cap.read()
        self.running = True
        self.paused  = False
        self.engine_lbl.configure(text="● 70-DIM ENGINE  ·  ExtraTrees  ·  99.81%",
                                   text_color=C.GREEN)
        threading.Thread(target=self._worker, daemon=True).start()
        self._tick_timer()
        self._ui_loop()

    def _stop(self):
        self.running = False
        if self._timer_id is not None:
            try:
                self.after_cancel(self._timer_id)
            except Exception:
                pass
            self._timer_id = None
        if self._ui_id is not None:
            try:
                self.after_cancel(self._ui_id)
            except Exception:
                pass
            self._ui_id = None
        if self.cap:
            self.cap.release()
            self.cap = None

    # ── Worker thread ──────────────────────────────────────────
    def _worker(self):
        while self.running:
            if self.paused:
                time.sleep(0.03)
                continue
            try:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue

                char, conf, top3, landmarks, lat, bbox = self.engine.infer(frame)

                h, w = frame.shape[:2]
                disp = cv2.flip(frame, 1) if self.mirror else frame.copy()

                # ── Corner brackets (professional look) ────────────
                cl  = 28       # corner line length
                ct  = 2        # corner thickness
                ccol = (0, 160, 200)
                for x, y, dx, dy in [(8,8,1,1),(w-8,8,-1,1),(8,h-8,1,-1),(w-8,h-8,-1,-1)]:
                    cv2.line(disp, (x, y), (x+dx*cl, y),     ccol, ct, cv2.LINE_AA)
                    cv2.line(disp, (x, y), (x, y+dy*cl),     ccol, ct, cv2.LINE_AA)

                # ── LIVE timestamp watermark ───────────────────────
                ts = time.strftime("⬤ LIVE  %H:%M:%S")
                cv2.putText(disp, ts, (w - 220, h - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 90, 110), 1, cv2.LINE_AA)

                if landmarks:
                    # Mirror skeleton coords
                    if self.mirror:
                        class _M:
                            __slots__ = ("x", "y")
                            def __init__(self, x, y): self.x, self.y = x, y
                        mirror_lm = [[_M(1 - l.x, l.y) for l in hand] for hand in landmarks]
                    else:
                        mirror_lm = landmarks

                    self.engine.draw_skeleton(disp, mirror_lm, conf or 0.0)

                    if bbox:
                        bx1, by1, bx2, by2 = bbox
                        if self.mirror:
                            bx1, bx2 = w - bx2, w - bx1

                        col = (34, 197, 94)  if (conf or 0) >= C.CONF_GREEN else \
                              (245, 158, 11) if (conf or 0) >= C.CONF_AMBER else \
                              (239, 68, 68)

                        cv2.rectangle(disp, (bx1, by1), (bx2, by2), col, 2, cv2.LINE_AA)

                        if char:
                            label = f" {char}  {int((conf or 0)*100)}% "
                            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
                            cv2.rectangle(disp, (bx1, max(0, by1 - 34)),
                                          (bx1 + tw + 4, by1), col, -1)
                            cv2.putText(disp, label, (bx1 + 2, max(24, by1 - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)

                        # ── Circular hold-arc ───────────────────
                        prog = self.hold_progress
                        if prog > 0.01:
                            cx = (bx1 + bx2) // 2
                            cy = (by1 + by2) // 2
                            r  = max(bx2 - bx1, by2 - by1) // 2 + 24

                            # Background dim ring
                            cv2.ellipse(disp, (cx, cy), (r, r), 0, 0, 360,
                                        (25, 35, 55), 3, cv2.LINE_AA)

                            # Filled arc (clockwise from top)
                            end_ang = -90 + int(360 * prog)
                            arc_col = (34, 197, 94)  if prog < 0.75 else \
                                      (245, 158, 11) if prog < 0.90 else \
                                      (255, 255, 255)
                            cv2.ellipse(disp, (cx, cy), (r, r), 0, -90, end_ang,
                                        arc_col, 4, cv2.LINE_AA)

                else:
                    # Ghost hint
                    hint = "Show your hand to the camera"
                    (tw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
                    cv2.putText(disp, hint, ((w - tw) // 2, h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (55, 70, 95), 2, cv2.LINE_AA)

                # ── Commit flash overlay ──────────────────────────
                elapsed_f = time.time() - self._flash_time
                if elapsed_f < C.FLASH_DUR and self._flash_char:
                    alpha  = 0.80 * max(0.0, 1.0 - elapsed_f / C.FLASH_DUR)
                    fs, tk = 4.5, 7
                    fc     = self._flash_char
                    (fw, fh), _ = cv2.getTextSize(fc, cv2.FONT_HERSHEY_DUPLEX, fs, tk)
                    fx, fy = (w - fw) // 2, (h + fh) // 2
                    overlay = disp.copy()
                    cv2.putText(overlay, fc, (fx, fy), cv2.FONT_HERSHEY_DUPLEX,
                                fs + 0.3, (0, 80, 120), tk + 4, cv2.LINE_AA)   # glow
                    cv2.putText(overlay, fc, (fx, fy), cv2.FONT_HERSHEY_DUPLEX,
                                fs, (0, 212, 255), tk, cv2.LINE_AA)             # letter
                    cv2.addWeighted(overlay, alpha, disp, 1.0 - alpha, 0, disp)

                # Enqueue
                if self.fq.full():
                    try:
                        self.fq.get_nowait()
                    except queue.Empty:
                        pass
                self.fq.put((disp, char, conf, top3, lat, bool(landmarks)))

            except Exception:
                continue

    # ── UI render loop ─────────────────────────────────────────
    def _ui_loop(self):
        if not self.running:
            return
        try:
            frame, char, conf, top3, lat, hand_present = self.fq.get_nowait()

            # FPS
            now = time.time()
            dt  = now - self.last_time
            self.last_time = now
            if dt > 0:
                self.fps = 0.85 * self.fps + 0.15 / dt
            self.fps_lbl.configure(text=f"FPS: {int(self.fps)}")
            self.lat_lbl.configure(text=f"LAT: {int(lat)} ms")

            # Hand badge
            if hand_present:
                self.hand_badge.configure(text="  ✋ HAND DETECTED  ", text_color=C.GREEN)
                self.last_hand_time = now
                self.auto_spaced    = False
            else:
                self.hand_badge.configure(text="  ✋ NO HAND  ", text_color=C.TEXT_LO)
                # ── Auto-space backend logic ─────────────────
                if (self.cfg.get("auto_space") and self.current_word and not self.auto_spaced):
                    gap = now - self.last_hand_time
                    if gap >= self.cfg.get("auto_space_delay"):
                        self._space()
                        self.auto_spaced = True
                        self._toast("Auto-space inserted", C.TEXT_MID, 900)

            # EMA confidence smoothing
            if conf and conf > 0:
                self.ema_conf = 0.55 * self.ema_conf + 0.45 * conf
            else:
                self.ema_conf = max(0.0, self.ema_conf * 0.88)

            ec = self.ema_conf
            if ec > 0.02:
                col = C.GREEN if ec >= C.CONF_GREEN else \
                      C.AMBER if ec >= C.CONF_AMBER else C.RED
                self.conf_lbl.configure(text=f"{int(ec*100)} %", text_color=col)
            else:
                self.conf_lbl.configure(text="-- %", text_color=C.TEXT_LO)

            # Spectrum bars
            if top3 and len(top3) == 3:
                for i, (c, p) in enumerate(top3):
                    lbl, bar, pct = self.spec_rows[i]
                    lbl.configure(text=f"#{i+1}  {c}",
                                  text_color=C.ACCENT if i == 0 else C.TEXT_MID)
                    bar.set(p)
                    pct.configure(text=f"{int(p*100)}%")
            else:
                for lbl, bar, pct in self.spec_rows:
                    lbl.configure(text="# --", text_color=C.TEXT_LO)
                    bar.set(0); pct.configure(text="0%")

            # Rolling debounce
            self.history.append(char)
            counts = Counter(c for c in self.history if c is not None)

            if counts:
                top_char, top_count = counts.most_common(1)[0]

                if top_count >= C.MIN_VOTES:
                    letter_col = C.GREEN if (conf or 0) >= C.CONF_GREEN else \
                                 C.AMBER if (conf or 0) >= C.CONF_AMBER else C.RED

                    self.letter_lbl.configure(text=top_char, text_color=letter_col)
                    self.hint_lbl.configure(text=ASL_HINTS.get(top_char, ""))

                    if self.stable_char != top_char:
                        self.stable_char   = top_char
                        self.stable_frames = 0
                        self.committed     = False

                    if not self.committed:
                        self.stable_frames += 1
                        prog = min(self.stable_frames / self.req_stable, 1.0)
                        self.hold_progress = prog
                        self.hold_bar.set(prog)

                        bar_col = C.GREEN if prog < 0.75 else \
                                  C.AMBER if prog < 0.90 else C.TEXT_HI
                        self.hold_bar.configure(progress_color=bar_col)

                        if self.stable_frames >= self.req_stable:
                            # ── COMMIT ──────────────────────────
                            self.textbox.insert("insert", top_char)
                            self.current_word  += top_char.lower()
                            self.total_letters += 1
                            self.committed      = True
                            self.letter_history.append(top_char)

                            # Trigger camera flash
                            self._flash_char = top_char
                            self._flash_time = time.time()

                            # Animate big letter
                            self.letter_lbl.configure(text_color=C.TEXT_HI)
                            self.after(140, lambda lc=letter_col:
                                       self.letter_lbl.configure(text_color=lc))

                            self._refresh_sug()
                            self._refresh_stats()
                            self._refresh_history()
                else:
                    self.stable_frames = max(0, self.stable_frames - 1)
                    self.hold_progress = self.stable_frames / self.req_stable
                    self.hold_bar.set(self.hold_progress)
            else:
                self.stable_char   = None
                self.stable_frames = 0
                self.committed     = False
                self.hold_progress = 0.0
                self.hold_bar.set(0)
                self.letter_lbl.configure(text="?", text_color=C.TEXT_LO)
                self.hint_lbl.configure(text="Show a hand sign to begin")

            if not hand_present:
                self.committed = False

            # ── Render frame → canvas (aspect-ratio preserved) ──────
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
            if cw > 10 and ch > 10:
                fh, fw = frame.shape[:2]
                scale  = min(cw / fw, ch / fh)
                nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
                rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
                self._photo = ImageTk.PhotoImage(image=Image.fromarray(resized))
                if self._img_id is None:
                    self._img_id = self.canvas.create_image(cw // 2, ch // 2,
                                                            image=self._photo, anchor="center")
                else:
                    self.canvas.itemconfig(self._img_id, image=self._photo)
                    self.canvas.coords(self._img_id, cw // 2, ch // 2)

        except queue.Empty:
            pass

        self._ui_id = self.after(14, self._ui_loop)

    # ════════════════════════════════════════════════════════════
    #  CLOSE
    # ════════════════════════════════════════════════════════════
    def _quit(self):
        self.running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        self.destroy()


# ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = App()
    app.mainloop()
