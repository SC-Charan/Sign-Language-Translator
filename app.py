"""
Sign Language Translator — High-Tier Real-Time ASL App
Powered by 70 Biomechanical Features | Animated Sign→Text Pipeline
Developed by Charan | KMEC

FEATURES:
  ✦ Full-screen live camera with animated skeleton overlay
  ✦ Massive animated letter display — watch signs become text in real-time
  ✦ Flying letter commit animation (letter pops into text buffer)
  ✦ Confidence color ring (green → amber → red)
  ✦ Hold-progress arc for letter commit
  ✦ Predictive word suggestions (spellchecker)
  ✦ Session stats (letters, words, session time)
  ✦ Copy to clipboard / Export to file
  ✦ Keyboard shortcuts (Space, Backspace, Enter=Speak, Escape=Clear)
  ✦ Hand-not-detected ghost overlay + status badge
  ✦ TTS via Windows SAPI
"""

import os
import sys
import time
import queue
import pickle
import logging
import threading
import subprocess
import winsound
import tkinter as tk
from collections import deque, Counter
from typing import Optional, Tuple, List
from datetime import timedelta

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
logging.getLogger('absl').setLevel(logging.ERROR)

import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageTk, ImageDraw, ImageFont
import customtkinter as ctk
from spellchecker import SpellChecker
from feature_extractor import extract_biomechanical_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
class C:
    # Colors
    BG_MAIN         = "#04060c"
    BG_SURFACE      = "#080c14"
    BG_CARD         = "#0e1320"
    BG_CARD_BORDER  = "#1a2235"
    ACCENT          = "#00d4ff"
    ACCENT_HOVER    = "#00b0d8"
    GREEN           = "#22c55e"
    AMBER           = "#f59e0b"
    RED             = "#ef4444"
    WHITE           = "#ffffff"
    MUTED           = "#475569"
    DIM             = "#1e293b"

    # Paths
    MODEL_PATH      = os.path.join(BASE_DIR, "model.p")
    TASK_PATH       = os.path.join(BASE_DIR, "hand_landmarker.task")

    # Detection / commit thresholds
    REQUIRED_STABLE  = 9       # frames before commit
    HISTORY_WINDOW   = 9       # rolling window
    MIN_VOTES        = 5       # votes needed in window to show letter
    CONF_GREEN       = 0.70    # ≥70% → green
    CONF_AMBER       = 0.45    # 45-70% → amber, <45% → red


# ─────────────────────────────────────────────
#  AUDIO / TTS
# ─────────────────────────────────────────────
class Audio:
    @staticmethod
    def chime():
        threading.Thread(target=lambda: _safe_beep(1500, 55), daemon=True).start()

    @staticmethod
    def speak(text: str):
        if not text.strip():
            return
        def _run():
            try:
                clean = text.replace('"', '').replace("'", "").strip()
                escaped = clean.replace("`", "``")
                ps_cmd = "(New-Object -ComObject SAPI.SpVoice).Speak('" + escaped + "')"
                subprocess.run(
                    ["powershell", "-WindowStyle", "Hidden", "-Command", ps_cmd],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
            except Exception:
                pass
        threading.Thread(target=_run, daemon=True).start()

def _safe_beep(freq, dur):
    try:
        winsound.Beep(freq, dur)
    except Exception:
        pass


# ─────────────────────────────────────────────
#  SIGN ENGINE
# ─────────────────────────────────────────────
class SignEngine:
    """70-Feature Biomechanical Pose Classifier"""
    def __init__(self):
        self.model    = self._load_model()
        self.detector = self._init_detector()

    def _load_model(self):
        if not os.path.exists(C.MODEL_PATH):
            return None
        try:
            with open(C.MODEL_PATH, "rb") as f:
                return pickle.load(f).get("model", None)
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
        if not self.detector or not self.model:
            return None, 0.0, [], None, 0.0, None

        h, w = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res    = self.detector.detect(mp_img)
        lat    = (time.perf_counter() - t0) * 1000.0

        if not res.hand_landmarks:
            return None, 0.0, [], None, lat, None

        hand     = res.hand_landmarks[0]
        features = extract_biomechanical_features(hand, frame_w=w, frame_h=h, mirror=False)

        xs  = [int(l.x * w) for l in hand]
        ys  = [int(l.y * h) for l in hand]
        bbox = (max(0, min(xs) - 20), max(0, min(ys) - 20),
                min(w, max(xs) + 20), min(h, max(ys) + 20))

        try:
            proba   = self.model.predict_proba(features)[0]
            classes = self.model.classes_
            idxs    = np.argsort(proba)[::-1]
            top3    = [(str(classes[i]), float(proba[i])) for i in idxs[:3]]
            return str(classes[idxs[0]]), float(proba[idxs[0]]), top3, res.hand_landmarks, lat, bbox
        except Exception:
            return None, 0.0, [], res.hand_landmarks, lat, bbox

    # ── Skeleton renderer ──────────────────────────────────────────
    CONNECTIONS = [
        (0,1),(1,2),(2,3),(3,4),          # thumb
        (0,5),(5,6),(6,7),(7,8),          # index
        (5,9),(9,10),(10,11),(11,12),     # middle
        (9,13),(13,14),(14,15),(15,16),   # ring
        (13,17),(17,18),(18,19),(19,20),  # pinky
        (0,17),                           # base
    ]

    def draw_skeleton(self, frame, multi_landmarks, conf: float = 1.0):
        h, w = frame.shape[:2]
        # pick bone color based on confidence
        if conf >= C.CONF_GREEN:
            bone_col = (34, 197, 94)       # green
        elif conf >= C.CONF_AMBER:
            bone_col = (245, 158, 11)      # amber
        else:
            bone_col = (239, 68, 68)       # red

        for hand in multi_landmarks:
            pts = [(int(l.x * w), int(l.y * h)) for l in hand]
            for s, e in self.CONNECTIONS:
                cv2.line(frame, pts[s], pts[e], bone_col, 2, cv2.LINE_AA)
            for i, (cx, cy) in enumerate(pts):
                r = 6 if i in (4, 8, 12, 16, 20) else 4   # fingertips bigger
                cv2.circle(frame, (cx, cy), r, (0, 212, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 2, (255, 255, 255), -1, cv2.LINE_AA)


# ─────────────────────────────────────────────
#  MAIN APPLICATION
# ─────────────────────────────────────────────
class App(ctk.CTk):
    """Sign Language Translator — Full-Tier Demo UI"""

    def __init__(self):
        super().__init__()
        self.title("Sign Language Translator  ✦  Real-Time ASL  ✦  KMEC")
        self.geometry("1500x900")
        self.minsize(1200, 760)
        self.configure(fg_color=C.BG_MAIN)

        self.engine = SignEngine()
        self.spell  = SpellChecker()

        # Camera
        self.cam_idx   = 0
        self.cap       = None
        self.running   = False
        self.paused    = False
        self.mirror    = True
        self.fq        = queue.Queue(maxsize=1)
        self._vid_th   = None

        # Detection state
        self.history       = deque(maxlen=C.HISTORY_WINDOW)
        self.stable_char   = None
        self.stable_frames = 0
        self.committed     = False
        self.current_word  = ""

        # Session stats
        self.session_start  = time.time()
        self.total_letters  = 0
        self.total_words    = 0

        # UI anim state
        self.fps         = 0.0
        self.last_time   = time.time()
        self.lat_ms      = 0.0
        self._photo      = None
        self._img_id     = None
        self._hand_seen  = False

        # For fly-in animation
        self._anim_char  = ""
        self._anim_alpha = 0.0  # 0→1 pulse
        self._anim_dir   = 1

        self._build_ui()
        self.bind_shortcuts()
        self.protocol("WM_DELETE_WINDOW", self._quit)
        self.after(60, self._start)

    # ══════════════════════════════════════════
    #  UI CONSTRUCTION
    # ══════════════════════════════════════════
    def _build_ui(self):
        # ── Left: Camera Panel ─────────────────────────────────────
        self.left = ctk.CTkFrame(self, fg_color="transparent")
        self.left.pack(side="left", fill="both", expand=True, padx=(14, 6), pady=14)

        # Camera title bar
        cam_header = ctk.CTkFrame(self.left, fg_color="transparent", height=36)
        cam_header.pack(fill="x")

        ctk.CTkLabel(
            cam_header, text="● LIVE CAMERA",
            font=("Consolas", 13, "bold"), text_color=C.GREEN
        ).pack(side="left")

        self.hand_badge = ctk.CTkLabel(
            cam_header, text="✋ HAND DETECTED",
            font=("Consolas", 11, "bold"), text_color=C.GREEN
        )
        self.hand_badge.pack(side="left", padx=16)

        self.fps_lbl = ctk.CTkLabel(
            cam_header, text="FPS: --",
            font=("Consolas", 11), text_color=C.MUTED
        )
        self.fps_lbl.pack(side="right", padx=4)

        self.lat_lbl = ctk.CTkLabel(
            cam_header, text="LAT: -- ms",
            font=("Consolas", 11), text_color=C.MUTED
        )
        self.lat_lbl.pack(side="right", padx=4)

        # Canvas
        self.cam_frame = ctk.CTkFrame(
            self.left, fg_color="#000000", corner_radius=16,
            border_width=1, border_color=C.BG_CARD_BORDER
        )
        self.cam_frame.pack(fill="both", expand=True, pady=(8, 0))

        self.canvas = tk.Canvas(
            self.cam_frame, bg="#000000", highlightthickness=0, bd=0
        )
        self.canvas.pack(fill="both", expand=True, padx=3, pady=3)

        # Camera controls bar
        ctrl_bar = ctk.CTkFrame(self.left, fg_color="transparent", height=40)
        ctrl_bar.pack(fill="x", pady=(8, 0))

        self.pause_btn = self._small_btn(ctrl_bar, "⏸  PAUSE", self._toggle_pause, fg=C.DIM)
        self.pause_btn.pack(side="left", padx=4)

        self._small_btn(ctrl_bar, "🔀  SWITCH CAM", self._switch_cam, fg=C.DIM).pack(side="left", padx=4)

        self.mirror_chk = ctk.CTkCheckBox(
            ctrl_bar, text="Mirror", font=("Inter", 12),
            text_color=C.WHITE, command=self._toggle_mirror
        )
        self.mirror_chk.select()
        self.mirror_chk.pack(side="left", padx=12)

        # ── Right: Detection + Output ──────────────────────────────
        self.right = ctk.CTkFrame(self, fg_color="transparent", width=490)
        self.right.pack(side="right", fill="y", padx=(6, 14), pady=14)
        self.right.pack_propagate(False)

        # ── Block 1: Big Letter Display ────────────────────────────
        self.letter_card = ctk.CTkFrame(
            self.right, fg_color=C.BG_CARD, corner_radius=20,
            border_width=1, border_color=C.BG_CARD_BORDER
        )
        self.letter_card.pack(fill="x")

        hdr = ctk.CTkFrame(self.letter_card, fg_color="transparent")
        hdr.pack(fill="x", padx=18, pady=(14, 0))

        ctk.CTkLabel(hdr, text="ACTIVE SIGN", font=("Consolas", 10, "bold"), text_color=C.ACCENT).pack(side="left")
        self.conf_lbl = ctk.CTkLabel(hdr, text="--", font=("Consolas", 11, "bold"), text_color=C.MUTED)
        self.conf_lbl.pack(side="right")

        # Giant letter
        self.letter_lbl = ctk.CTkLabel(
            self.letter_card, text="?",
            font=("Inter", 108, "bold"), text_color=C.MUTED
        )
        self.letter_lbl.pack(pady=(4, 0))

        # Hold-progress bar (commit arc)
        self.hold_bar = ctk.CTkProgressBar(
            self.letter_card, height=7,
            fg_color="#070b16", progress_color=C.ACCENT
        )
        self.hold_bar.set(0)
        self.hold_bar.pack(fill="x", padx=28, pady=(0, 10))

        # Top-3 spectrum
        spec = ctk.CTkFrame(self.letter_card, fg_color="transparent")
        spec.pack(fill="x", padx=18, pady=(0, 14))

        self.spec_rows = []
        colors = [C.ACCENT, "#334155", "#1e293b"]
        for i in range(3):
            row = ctk.CTkFrame(spec, fg_color="transparent")
            row.pack(fill="x", pady=1)
            lbl = ctk.CTkLabel(row, text=f"#{i+1} --", width=55, anchor="w",
                               font=("Consolas", 10, "bold"), text_color=C.MUTED)
            lbl.pack(side="left")
            bar = ctk.CTkProgressBar(row, height=5, fg_color="#060a14", progress_color=colors[i])
            bar.set(0)
            bar.pack(side="left", fill="x", expand=True, padx=6)
            pct = ctk.CTkLabel(row, text="0%", width=36, anchor="e",
                               font=("Consolas", 10), text_color=C.MUTED)
            pct.pack(side="right")
            self.spec_rows.append((lbl, bar, pct))

        # ── Block 2: Translation Output ────────────────────────────
        self.out_card = ctk.CTkFrame(
            self.right, fg_color=C.BG_CARD, corner_radius=20,
            border_width=1, border_color=C.BG_CARD_BORDER
        )
        self.out_card.pack(fill="both", expand=True, pady=(12, 0))

        out_hdr = ctk.CTkFrame(self.out_card, fg_color="transparent")
        out_hdr.pack(fill="x", padx=18, pady=(14, 4))

        ctk.CTkLabel(out_hdr, text="TRANSLATION", font=("Consolas", 10, "bold"), text_color=C.ACCENT).pack(side="left")

        # Stat badges
        self.stat_lbl = ctk.CTkLabel(
            out_hdr, text="0 letters  ·  0 words",
            font=("Consolas", 9), text_color=C.MUTED
        )
        self.stat_lbl.pack(side="right")

        # Suggestion strip
        ctk.CTkLabel(self.out_card, text="SUGGESTIONS", font=("Consolas", 9, "bold"), text_color=C.MUTED).pack(anchor="w", padx=18)
        self.sug_strip = ctk.CTkFrame(self.out_card, fg_color="transparent", height=34)
        self.sug_strip.pack(fill="x", padx=14, pady=(2, 6))

        # Text buffer
        self.textbox = ctk.CTkTextbox(
            self.out_card,
            font=("Inter", 26, "bold"),
            fg_color="#060910",
            text_color=C.ACCENT,
            corner_radius=12,
            border_width=1,
            border_color=C.BG_CARD_BORDER,
            wrap="word"
        )
        self.textbox.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        # Action buttons
        btn_row = ctk.CTkFrame(self.out_card, fg_color="transparent")
        btn_row.pack(fill="x", padx=14, pady=(0, 14))

        self._action_btn(btn_row, "SPACE ␣",   self._space,   C.DIM).pack(side="left", padx=3)
        self._action_btn(btn_row, "DELETE ⌫",  self._bksp,    C.DIM).pack(side="left", padx=3)
        self._action_btn(btn_row, "SPEAK 🔊",  self._speak,   C.ACCENT, text_col="#000").pack(side="left", padx=3)
        self._action_btn(btn_row, "COPY 📋",   self._copy,    "#1d4ed8").pack(side="left", padx=3)
        self._action_btn(btn_row, "EXPORT 💾", self._export,  "#7c3aed").pack(side="left", padx=3)
        self._action_btn(btn_row, "CLEAR",     self._clear,   C.RED).pack(side="right", padx=3)

        # ── Session Stats Bar (bottom of right panel) ──────────────
        stats_bar = ctk.CTkFrame(self.right, fg_color=C.BG_CARD, corner_radius=12,
                                 border_width=1, border_color=C.BG_CARD_BORDER, height=48)
        stats_bar.pack(fill="x", pady=(10, 0))
        stats_bar.pack_propagate(False)

        self.time_lbl   = ctk.CTkLabel(stats_bar, text="⏱  0:00", font=("Consolas", 11, "bold"), text_color=C.MUTED)
        self.time_lbl.pack(side="left", padx=14)

        self.engine_lbl = ctk.CTkLabel(stats_bar, text="● 70-DIM ENGINE READY",
                                       font=("Consolas", 10, "bold"), text_color=C.GREEN)
        self.engine_lbl.pack(side="right", padx=14)

    # ── Helper widgets ─────────────────────────────────────────────
    def _small_btn(self, parent, text, cmd, fg=None):
        return ctk.CTkButton(
            parent, text=text, width=110, height=30, corner_radius=8,
            fg_color=fg or C.DIM, hover_color=C.BG_CARD_BORDER,
            font=("Inter", 11, "bold"), text_color=C.WHITE, command=cmd
        )

    def _action_btn(self, parent, text, cmd, fg, text_col=None):
        return ctk.CTkButton(
            parent, text=text, width=76, height=34, corner_radius=9,
            fg_color=fg, hover_color=C.BG_CARD_BORDER,
            font=("Inter", 10, "bold"), text_color=text_col or C.WHITE, command=cmd
        )

    # ══════════════════════════════════════════
    #  KEYBOARD SHORTCUTS
    # ══════════════════════════════════════════
    def bind_shortcuts(self):
        self.bind("<space>",     lambda e: self._space())
        self.bind("<BackSpace>", lambda e: self._bksp())
        self.bind("<Return>",    lambda e: self._speak())
        self.bind("<Escape>",    lambda e: self._clear())
        self.bind("<Tab>",       lambda e: self._copy())

    # ══════════════════════════════════════════
    #  CAMERA CONTROLS
    # ══════════════════════════════════════════
    def _toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.configure(text="▶  RESUME" if self.paused else "⏸  PAUSE")

    def _toggle_mirror(self):
        self.mirror = self.mirror_chk.get() == 1

    def _switch_cam(self):
        self.cam_idx = 1 - self.cam_idx
        self._stop()
        self.after(300, self._start)

    # ══════════════════════════════════════════
    #  TEXT ACTIONS
    # ══════════════════════════════════════════
    def _space(self):
        self.textbox.insert("insert", " ")
        self.total_words += 1
        self.current_word = ""
        self._refresh_suggestions()
        self._refresh_stats()

    def _bksp(self):
        content = self.textbox.get("1.0", "end-1c")
        if content:
            self.textbox.delete("end-2c", "end-1c")
        if self.current_word:
            self.current_word = self.current_word[:-1]
        self._refresh_suggestions()

    def _speak(self):
        txt = self.textbox.get("1.0", "end-1c").strip()
        if txt:
            Audio.speak(txt)

    def _clear(self):
        self.textbox.delete("1.0", "end")
        self.current_word = ""
        self._refresh_suggestions()

    def _copy(self):
        txt = self.textbox.get("1.0", "end-1c")
        if txt:
            self.clipboard_clear()
            self.clipboard_append(txt)

    def _export(self):
        txt = self.textbox.get("1.0", "end-1c").strip()
        if not txt:
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path  = os.path.join(BASE_DIR, f"session_{stamp}.txt")
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(txt)
        except Exception:
            pass

    # ══════════════════════════════════════════
    #  SUGGESTIONS
    # ══════════════════════════════════════════
    def _refresh_suggestions(self):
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
                self.sug_strip, text=word.upper(), width=88, height=28,
                corner_radius=12, fg_color="#182030", hover_color=C.ACCENT,
                text_color=C.WHITE, font=("Inter", 10, "bold"),
                command=lambda w=word: self._apply_sug(w)
            ).pack(side="left", padx=3)

    def _apply_sug(self, word: str):
        if self.current_word:
            self.textbox.delete(f"end-{len(self.current_word)+1}c", "end-1c")
        self.textbox.insert("insert", word.upper() + " ")
        self.total_words += 1
        self.current_word = ""
        self._refresh_suggestions()
        self._refresh_stats()

    # ══════════════════════════════════════════
    #  SESSION STATS
    # ══════════════════════════════════════════
    def _refresh_stats(self):
        self.stat_lbl.configure(
            text=f"{self.total_letters} letters  ·  {self.total_words} words"
        )

    def _tick_timer(self):
        elapsed = int(time.time() - self.session_start)
        self.time_lbl.configure(text=f"⏱  {timedelta(seconds=elapsed)}"[:10])
        self.after(1000, self._tick_timer)

    # ══════════════════════════════════════════
    #  CAMERA / VIDEO SYSTEM
    # ══════════════════════════════════════════
    def _start(self):
        if self.running:
            return

        self.cap = cv2.VideoCapture(self.cam_idx, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.cam_idx)
        if not self.cap.isOpened():
            self.engine_lbl.configure(text="● CAMERA ERROR", text_color=C.RED)
            return

        # Warm up
        for _ in range(3):
            self.cap.read()

        self.running = True
        self.paused  = False
        self.engine_lbl.configure(text="● 70-DIM ENGINE ACTIVE", text_color=C.GREEN)

        self._vid_th = threading.Thread(target=self._worker, daemon=True)
        self._vid_th.start()
        self._tick_timer()
        self._ui_loop()

    def _stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.engine_lbl.configure(text="● STANDBY", text_color=C.MUTED)

    def _worker(self):
        """Background thread: grab → infer → annotate → enqueue"""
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

                # Flip for display
                disp = cv2.flip(frame, 1) if self.mirror else frame.copy()
                h, w = frame.shape[:2]

                if landmarks:
                    # Mirror skeleton coords if needed
                    if self.mirror:
                        class _M:
                            __slots__ = ("x", "y")
                            def __init__(self, x, y): self.x, self.y = x, y
                        flipped = [[_M(1 - l.x, l.y) for l in hand] for hand in landmarks]
                    else:
                        flipped = landmarks

                    self.engine.draw_skeleton(disp, flipped, conf if conf else 0.0)

                    # Bounding box
                    if bbox:
                        bx1, by1, bx2, by2 = bbox
                        if self.mirror:
                            bx1, bx2 = w - bx2, w - bx1
                        col = (34, 197, 94) if (conf or 0) >= C.CONF_GREEN else \
                              (245, 158, 11) if (conf or 0) >= C.CONF_AMBER else \
                              (239, 68, 68)
                        cv2.rectangle(disp, (bx1, by1), (bx2, by2), col, 2, cv2.LINE_AA)
                        if char:
                            label = f" {char}  {int((conf or 0)*100)}% "
                            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                            cv2.rectangle(disp, (bx1, max(0, by1 - 36)), (bx1 + tw + 4, by1), col, -1)
                            cv2.putText(disp, label, (bx1 + 2, max(26, by1 - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
                else:
                    # Ghost overlay: "No hand detected"
                    overlay = disp.copy()
                    cv2.putText(overlay, "Show your hand to the camera",
                                (w // 2 - 230, h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 100, 120), 2, cv2.LINE_AA)
                    cv2.addWeighted(overlay, 0.4, disp, 0.6, 0, disp)

                if self.fq.full():
                    try:
                        self.fq.get_nowait()
                    except queue.Empty:
                        pass

                self.fq.put((disp, char, conf, top3, lat, bool(landmarks)))
            except Exception:
                continue

    # ══════════════════════════════════════════
    #  UI RENDER LOOP
    # ══════════════════════════════════════════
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
                self.fps = 0.85 * self.fps + 0.15 * (1.0 / dt)

            self.fps_lbl.configure(text=f"FPS: {int(self.fps)}")
            self.lat_lbl.configure(text=f"LAT: {int(lat)} ms")

            # Hand badge
            self._hand_seen = hand_present
            if hand_present:
                self.hand_badge.configure(text="✋ HAND DETECTED", text_color=C.GREEN)
            else:
                self.hand_badge.configure(text="✋ NO HAND", text_color=C.MUTED)

            # Spectrum bars
            if top3 and len(top3) == 3:
                for i, (c, p) in enumerate(top3):
                    lbl, bar, pct = self.spec_rows[i]
                    lbl.configure(text=f"#{i+1} {c}",
                                  text_color=C.ACCENT if i == 0 else C.MUTED)
                    bar.set(p)
                    pct.configure(text=f"{int(p*100)}%")
            else:
                for i, (lbl, bar, pct) in enumerate(self.spec_rows):
                    lbl.configure(text=f"#{i+1} --", text_color=C.MUTED)
                    bar.set(0)
                    pct.configure(text="0%")

            # Confidence badge color
            if conf and conf > 0:
                col = C.GREEN if conf >= C.CONF_GREEN else C.AMBER if conf >= C.CONF_AMBER else C.RED
                self.conf_lbl.configure(text=f"{int(conf*100)}%", text_color=col)
            else:
                self.conf_lbl.configure(text="--", text_color=C.MUTED)

            # Rolling debounce
            self.history.append(char)
            counts = Counter(c for c in self.history if c is not None)

            if counts:
                top_char, top_count = counts.most_common(1)[0]

                if top_count >= C.MIN_VOTES:
                    # Confidence color for big letter
                    letter_col = C.GREEN if (conf or 0) >= C.CONF_GREEN else \
                                 C.AMBER if (conf or 0) >= C.CONF_AMBER else C.RED

                    self.letter_lbl.configure(text=top_char, text_color=letter_col)

                    if self.stable_char != top_char:
                        self.stable_char   = top_char
                        self.stable_frames = 0
                        self.committed     = False

                    if not self.committed:
                        self.stable_frames += 1
                        progress = min(self.stable_frames / C.REQUIRED_STABLE, 1.0)
                        self.hold_bar.set(progress)

                        if self.stable_frames >= C.REQUIRED_STABLE:
                            # ── COMMIT ──────────────────────────
                            self.textbox.insert("insert", top_char)
                            self.current_word  += top_char.lower()
                            self.total_letters += 1
                            self.committed      = True
                            self._refresh_suggestions()
                            self._refresh_stats()
                            Audio.chime()
                            # Flash letter white on commit
                            self.letter_lbl.configure(text_color=C.WHITE)
                            self.after(120, lambda: self.letter_lbl.configure(text_color=letter_col))
                else:
                    self.stable_frames = max(0, self.stable_frames - 1)
                    self.hold_bar.set(self.stable_frames / C.REQUIRED_STABLE)
            else:
                # No hand → reset
                self.stable_char   = None
                self.stable_frames = 0
                self.committed     = False
                self.hold_bar.set(0)
                self.letter_lbl.configure(text="?", text_color=C.MUTED)

            # Reset committed flag when hand leaves so next sign works
            if not hand_present:
                self.committed = False

            # ── Render frame to canvas ──────────────────────────────
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
            if cw > 10 and ch > 10:
                rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (cw, ch), interpolation=cv2.INTER_NEAREST)
                self._photo = ImageTk.PhotoImage(image=Image.fromarray(resized))
                if self._img_id is None:
                    self._img_id = self.canvas.create_image(cw // 2, ch // 2,
                                                            image=self._photo, anchor="center")
                else:
                    self.canvas.itemconfig(self._img_id, image=self._photo)
                    self.canvas.coords(self._img_id, cw // 2, ch // 2)

        except queue.Empty:
            pass

        self.after(14, self._ui_loop)

    # ══════════════════════════════════════════
    #  CLOSE
    # ══════════════════════════════════════════
    def _quit(self):
        self.running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        self.destroy()


# ─────────────────────────────────────────────
if __name__ == "__main__":
    app = App()
    app.mainloop()
