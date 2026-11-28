"""
Sign Language Translator — High-Tier Real-Time ASL App v3
Powered by 70 Biomechanical Features | Animated Sign→Text Pipeline
Developed by Charan | KMEC

NEW IN v3:
  ✦ No beep — silent commits
  ✦ Circular hold-arc drawn ON the camera around your hand
  ✦ Big letter flash overlay on camera when a letter commits
  ✦ Letter history chips row (last 12 letters)
  ✦ Sensitivity slider (tune hold speed: fast ↔ slow)
  ✦ ASL hand-shape hint under the big letter display
  ✦ Confidence color ring (green → amber → red) on skeleton
  ✦ Predictive word suggestions | Copy | Export | TTS
  ✦ Keyboard shortcuts: Space, Backspace, Enter, Escape, Tab
"""

import os
import time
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
from PIL import Image, ImageTk, ImageDraw, ImageFont
import customtkinter as ctk
from spellchecker import SpellChecker
from feature_extractor import extract_biomechanical_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


# ─────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────
class C:
    BG_MAIN        = "#04060c"
    BG_CARD        = "#0d1120"
    BG_CARD_BORDER = "#1a2235"
    ACCENT         = "#00d4ff"
    GREEN          = "#22c55e"
    AMBER          = "#f59e0b"
    RED            = "#ef4444"
    WHITE          = "#ffffff"
    MUTED          = "#475569"
    DIM            = "#1e293b"

    MODEL_PATH     = os.path.join(BASE_DIR, "model.p")
    TASK_PATH      = os.path.join(BASE_DIR, "hand_landmarker.task")

    HISTORY_WINDOW = 9    # rolling prediction window
    MIN_VOTES      = 5    # votes needed to show letter
    CONF_GREEN     = 0.70
    CONF_AMBER     = 0.45

    FLASH_DURATION = 0.38  # seconds for commit flash overlay


# ─────────────────────────────────────────────────────────
#  ASL SIGN HINTS  (what the hand shape looks like)
# ─────────────────────────────────────────────────────────
ASL_HINTS = {
    "A": "Fist · thumb rests on side",
    "B": "4 fingers upright · thumb folded in",
    "C": "Curved C shape (thumb & fingers)",
    "D": "Index up · others curve to thumb",
    "E": "Fingers bent · thumb tucked under",
    "F": "Index & thumb circle · others up",
    "G": "Index points sideways · thumb parallel",
    "H": "Index & middle point sideways",
    "I": "Pinky finger only upright",
    "K": "Index & middle up · thumb between",
    "L": "L-shape: index up · thumb out",
    "M": "3 fingers over thumb",
    "N": "2 fingers over thumb",
    "O": "Fingers & thumb form an O",
    "P": "K shape pointed down",
    "Q": "G shape pointed down",
    "R": "Index & middle crossed",
    "S": "Fist · thumb over fingers",
    "T": "Thumb between index & middle",
    "U": "Index & middle up together",
    "V": "Peace sign: index & middle apart",
    "W": "Index, middle & ring up apart",
    "X": "Index hooked/crooked",
    "Y": "Thumb & pinky out · 'hang loose'",
}


# ─────────────────────────────────────────────────────────
#  TTS  (no beep — only speak on demand)
# ─────────────────────────────────────────────────────────
class Audio:
    @staticmethod
    def speak(text: str):
        if not text.strip():
            return
        def _run():
            try:
                clean   = text.replace('"', '').replace("'", "").strip()
                escaped = clean.replace("`", "``")
                ps_cmd  = "(New-Object -ComObject SAPI.SpVoice).Speak('" + escaped + "')"
                subprocess.run(
                    ["powershell", "-WindowStyle", "Hidden", "-Command", ps_cmd],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
            except Exception:
                pass
        threading.Thread(target=_run, daemon=True).start()


# ─────────────────────────────────────────────────────────
#  SIGN ENGINE
# ─────────────────────────────────────────────────────────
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
        """Returns (char, conf, top3, landmarks, latency_ms, bbox_original_space)"""
        t0 = time.perf_counter()
        if not self.detector or not self.model:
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
        bone_col = (34, 197, 94)  if conf >= C.CONF_GREEN else \
                   (245, 158, 11) if conf >= C.CONF_AMBER else \
                   (239, 68, 68)
        for hand in multi_landmarks:
            pts = [(int(l.x * w), int(l.y * h)) for l in hand]
            for s, e in self.CONNECTIONS:
                cv2.line(frame, pts[s], pts[e], bone_col, 2, cv2.LINE_AA)
            for i, (cx, cy) in enumerate(pts):
                r = 7 if i in (4, 8, 12, 16, 20) else 4
                cv2.circle(frame, (cx, cy), r, (0, 212, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 2, (255, 255, 255), -1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────
#  MAIN APPLICATION
# ─────────────────────────────────────────────────────────
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Sign Language Translator  ✦  Real-Time ASL  ✦  KMEC")
        self.geometry("1540x920")
        self.minsize(1200, 760)
        self.configure(fg_color=C.BG_MAIN)

        self.engine = SignEngine()
        self.spell  = SpellChecker()

        # Camera
        self.cam_idx = 0
        self.cap     = None
        self.running = False
        self.paused  = False
        self.mirror  = True
        self.fq      = queue.Queue(maxsize=1)

        # Detection state (only written in _ui_loop / main thread)
        self.history       = deque(maxlen=C.HISTORY_WINDOW)
        self.stable_char   = None
        self.stable_frames = 0
        self.committed     = False
        self.current_word  = ""
        self.required_stable = 9  # adjustable via slider

        # Shared state read by worker thread (read-only from worker)
        self.hold_progress    = 0.0   # 0.0 → 1.0
        self._flash_char      = ""
        self._flash_time      = 0.0

        # Session stats
        self.session_start = time.time()
        self.total_letters = 0
        self.total_words   = 0
        self.letter_history: deque = deque(maxlen=14)

        # UI perf
        self.fps       = 0.0
        self.last_time = time.time()
        self._photo    = None
        self._img_id   = None

        self._build_ui()
        self._bind_keys()
        self.protocol("WM_DELETE_WINDOW", self._quit)
        self.after(60, self._start)

    # ══════════════════════════════════════════════
    #  UI CONSTRUCTION
    # ══════════════════════════════════════════════
    def _build_ui(self):
        # ── LEFT: Camera panel ─────────────────────────────────────
        left = ctk.CTkFrame(self, fg_color="transparent")
        left.pack(side="left", fill="both", expand=True, padx=(14, 6), pady=14)

        # Header bar
        cam_hdr = ctk.CTkFrame(left, fg_color="transparent", height=34)
        cam_hdr.pack(fill="x")

        ctk.CTkLabel(cam_hdr, text="● LIVE CAMERA",
                     font=("Consolas", 13, "bold"), text_color=C.GREEN).pack(side="left")

        self.hand_badge = ctk.CTkLabel(cam_hdr, text="✋  NO HAND",
                                       font=("Consolas", 11, "bold"), text_color=C.MUTED)
        self.hand_badge.pack(side="left", padx=14)

        self.lat_lbl = ctk.CTkLabel(cam_hdr, text="LAT: -- ms",
                                    font=("Consolas", 10), text_color=C.MUTED)
        self.lat_lbl.pack(side="right", padx=4)

        self.fps_lbl = ctk.CTkLabel(cam_hdr, text="FPS: --",
                                    font=("Consolas", 10), text_color=C.MUTED)
        self.fps_lbl.pack(side="right", padx=4)

        # Canvas
        cam_card = ctk.CTkFrame(left, fg_color="#000000", corner_radius=16,
                                border_width=1, border_color=C.BG_CARD_BORDER)
        cam_card.pack(fill="both", expand=True, pady=(8, 0))

        self.canvas = tk.Canvas(cam_card, bg="#000000", highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True, padx=3, pady=3)

        # Controls bar
        ctrl = ctk.CTkFrame(left, fg_color="transparent", height=40)
        ctrl.pack(fill="x", pady=(8, 0))

        self.pause_btn = ctk.CTkButton(ctrl, text="⏸  PAUSE", width=100, height=30,
                                       corner_radius=8, fg_color=C.DIM,
                                       hover_color=C.BG_CARD_BORDER,
                                       font=("Inter", 11, "bold"), text_color=C.WHITE,
                                       command=self._toggle_pause)
        self.pause_btn.pack(side="left", padx=4)

        ctk.CTkButton(ctrl, text="🔀  SWITCH CAM", width=118, height=30,
                      corner_radius=8, fg_color=C.DIM, hover_color=C.BG_CARD_BORDER,
                      font=("Inter", 11, "bold"), text_color=C.WHITE,
                      command=self._switch_cam).pack(side="left", padx=4)

        self.mirror_chk = ctk.CTkCheckBox(ctrl, text="Mirror", font=("Inter", 12),
                                          text_color=C.WHITE, command=self._toggle_mirror)
        self.mirror_chk.select()
        self.mirror_chk.pack(side="left", padx=10)

        # ── RIGHT: Detection + Output ──────────────────────────────
        right = ctk.CTkFrame(self, fg_color="transparent", width=500)
        right.pack(side="right", fill="y", padx=(6, 14), pady=14)
        right.pack_propagate(False)

        # ── Block 1: Big Letter Card ───────────────────────────────
        letter_card = ctk.CTkFrame(right, fg_color=C.BG_CARD, corner_radius=20,
                                   border_width=1, border_color=C.BG_CARD_BORDER)
        letter_card.pack(fill="x")

        hdr = ctk.CTkFrame(letter_card, fg_color="transparent")
        hdr.pack(fill="x", padx=18, pady=(14, 0))
        ctk.CTkLabel(hdr, text="ACTIVE SIGN", font=("Consolas", 10, "bold"),
                     text_color=C.ACCENT).pack(side="left")
        self.conf_lbl = ctk.CTkLabel(hdr, text="--", font=("Consolas", 11, "bold"),
                                     text_color=C.MUTED)
        self.conf_lbl.pack(side="right")

        # Giant letter
        self.letter_lbl = ctk.CTkLabel(letter_card, text="?",
                                        font=("Inter", 110, "bold"), text_color=C.MUTED)
        self.letter_lbl.pack(pady=(2, 0))

        # ASL hint
        self.hint_lbl = ctk.CTkLabel(letter_card, text="Show a hand sign to begin",
                                      font=("Inter", 11), text_color=C.MUTED)
        self.hint_lbl.pack(pady=(0, 4))

        # Hold-progress bar
        self.hold_bar = ctk.CTkProgressBar(letter_card, height=7,
                                            fg_color="#070b16", progress_color=C.ACCENT)
        self.hold_bar.set(0)
        self.hold_bar.pack(fill="x", padx=28, pady=(0, 10))

        # Sensitivity slider
        sens_row = ctk.CTkFrame(letter_card, fg_color="transparent")
        sens_row.pack(fill="x", padx=18, pady=(0, 4))
        ctk.CTkLabel(sens_row, text="HOLD SPEED", font=("Consolas", 9, "bold"),
                     text_color=C.MUTED).pack(side="left")
        ctk.CTkLabel(sens_row, text="FAST", font=("Consolas", 9),
                     text_color=C.MUTED).pack(side="left", padx=(8, 0))
        self.sens_slider = ctk.CTkSlider(sens_row, from_=4, to=20, number_of_steps=16,
                                          width=130, button_color=C.ACCENT,
                                          button_hover_color=C.GREEN,
                                          command=self._on_sensitivity)
        self.sens_slider.set(9)
        self.sens_slider.pack(side="left", padx=4)
        ctk.CTkLabel(sens_row, text="SLOW", font=("Consolas", 9),
                     text_color=C.MUTED).pack(side="left")
        self.sens_val_lbl = ctk.CTkLabel(sens_row, text="9 fr",
                                          font=("Consolas", 9), text_color=C.ACCENT)
        self.sens_val_lbl.pack(side="right")

        # Top-3 spectrum
        spec = ctk.CTkFrame(letter_card, fg_color="transparent")
        spec.pack(fill="x", padx=18, pady=(0, 14))
        self.spec_rows = []
        colors = [C.ACCENT, "#334155", "#1e293b"]
        for i in range(3):
            row = ctk.CTkFrame(spec, fg_color="transparent")
            row.pack(fill="x", pady=1)
            lbl = ctk.CTkLabel(row, text=f"#{i+1} --", width=55, anchor="w",
                               font=("Consolas", 10, "bold"), text_color=C.MUTED)
            lbl.pack(side="left")
            bar = ctk.CTkProgressBar(row, height=5, fg_color="#060a14",
                                     progress_color=colors[i])
            bar.set(0)
            bar.pack(side="left", fill="x", expand=True, padx=6)
            pct = ctk.CTkLabel(row, text="0%", width=36, anchor="e",
                               font=("Consolas", 10), text_color=C.MUTED)
            pct.pack(side="right")
            self.spec_rows.append((lbl, bar, pct))

        # ── Block 2: Translation Output ────────────────────────────
        out_card = ctk.CTkFrame(right, fg_color=C.BG_CARD, corner_radius=20,
                                border_width=1, border_color=C.BG_CARD_BORDER)
        out_card.pack(fill="both", expand=True, pady=(12, 0))

        out_hdr = ctk.CTkFrame(out_card, fg_color="transparent")
        out_hdr.pack(fill="x", padx=18, pady=(14, 4))
        ctk.CTkLabel(out_hdr, text="TRANSLATION", font=("Consolas", 10, "bold"),
                     text_color=C.ACCENT).pack(side="left")
        self.stat_lbl = ctk.CTkLabel(out_hdr, text="0 letters · 0 words",
                                     font=("Consolas", 9), text_color=C.MUTED)
        self.stat_lbl.pack(side="right")

        # Suggestions
        ctk.CTkLabel(out_card, text="SUGGESTIONS", font=("Consolas", 9, "bold"),
                     text_color=C.MUTED).pack(anchor="w", padx=18)
        self.sug_strip = ctk.CTkFrame(out_card, fg_color="transparent", height=34)
        self.sug_strip.pack(fill="x", padx=14, pady=(2, 4))

        # Letter history chips
        ctk.CTkLabel(out_card, text="LETTER HISTORY", font=("Consolas", 9, "bold"),
                     text_color=C.MUTED).pack(anchor="w", padx=18)
        self.hist_strip = ctk.CTkFrame(out_card, fg_color="transparent", height=34)
        self.hist_strip.pack(fill="x", padx=14, pady=(2, 4))

        # Text buffer
        self.textbox = ctk.CTkTextbox(
            out_card,
            font=("Inter", 28, "bold"),
            fg_color="#05080f",
            text_color=C.ACCENT,
            corner_radius=12,
            border_width=1,
            border_color=C.BG_CARD_BORDER,
            wrap="word"
        )
        self.textbox.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        # Action buttons
        btn_row = ctk.CTkFrame(out_card, fg_color="transparent")
        btn_row.pack(fill="x", padx=14, pady=(0, 14))
        self._abtn(btn_row, "SPACE ␣",   self._space,  C.DIM).pack(side="left", padx=3)
        self._abtn(btn_row, "DELETE ⌫",  self._bksp,   C.DIM).pack(side="left", padx=3)
        self._abtn(btn_row, "SPEAK 🔊",  self._speak,  C.ACCENT, "#000").pack(side="left", padx=3)
        self._abtn(btn_row, "COPY 📋",   self._copy,   "#1d4ed8").pack(side="left", padx=3)
        self._abtn(btn_row, "EXPORT 💾", self._export, "#7c3aed").pack(side="left", padx=3)
        self._abtn(btn_row, "CLEAR",     self._clear,  C.RED).pack(side="right", padx=3)

        # ── Bottom stats bar ───────────────────────────────────────
        bot = ctk.CTkFrame(right, fg_color=C.BG_CARD, corner_radius=12,
                           border_width=1, border_color=C.BG_CARD_BORDER, height=46)
        bot.pack(fill="x", pady=(10, 0))
        bot.pack_propagate(False)

        self.time_lbl = ctk.CTkLabel(bot, text="⏱  0:00",
                                     font=("Consolas", 11, "bold"), text_color=C.MUTED)
        self.time_lbl.pack(side="left", padx=14)

        self.engine_lbl = ctk.CTkLabel(bot, text="● 70-DIM ENGINE READY",
                                       font=("Consolas", 10, "bold"), text_color=C.GREEN)
        self.engine_lbl.pack(side="right", padx=14)

    def _abtn(self, parent, text, cmd, fg, text_col=None):
        return ctk.CTkButton(parent, text=text, width=76, height=34, corner_radius=9,
                             fg_color=fg, hover_color=C.BG_CARD_BORDER,
                             font=("Inter", 10, "bold"),
                             text_color=text_col or C.WHITE, command=cmd)

    # ══════════════════════════════════════════════
    #  KEYBOARD SHORTCUTS
    # ══════════════════════════════════════════════
    def _bind_keys(self):
        self.bind("<space>",     lambda e: self._space())
        self.bind("<BackSpace>", lambda e: self._bksp())
        self.bind("<Return>",    lambda e: self._speak())
        self.bind("<Escape>",    lambda e: self._clear())
        self.bind("<Tab>",       lambda e: self._copy())

    # ══════════════════════════════════════════════
    #  CONTROLS
    # ══════════════════════════════════════════════
    def _toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.configure(text="▶  RESUME" if self.paused else "⏸  PAUSE")

    def _toggle_mirror(self):
        self.mirror = self.mirror_chk.get() == 1

    def _switch_cam(self):
        self.cam_idx = 1 - self.cam_idx
        self._stop()
        self.after(300, self._start)

    def _on_sensitivity(self, val):
        self.required_stable = max(4, int(val))
        self.sens_val_lbl.configure(text=f"{self.required_stable} fr")

    # ══════════════════════════════════════════════
    #  TEXT ACTIONS
    # ══════════════════════════════════════════════
    def _space(self):
        self.textbox.insert("insert", " ")
        if self.current_word:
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

    # ══════════════════════════════════════════════
    #  SUGGESTIONS
    # ══════════════════════════════════════════════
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

    # ══════════════════════════════════════════════
    #  LETTER HISTORY CHIPS
    # ══════════════════════════════════════════════
    def _refresh_history(self):
        for w in self.hist_strip.winfo_children():
            w.destroy()
        for ch in self.letter_history:
            ctk.CTkLabel(
                self.hist_strip, text=ch, width=28, height=28,
                corner_radius=8,
                fg_color="#0a1428",
                font=("Inter", 13, "bold"), text_color=C.ACCENT
            ).pack(side="left", padx=2)

    # ══════════════════════════════════════════════
    #  STATS
    # ══════════════════════════════════════════════
    def _refresh_stats(self):
        self.stat_lbl.configure(text=f"{self.total_letters} letters · {self.total_words} words")

    def _tick_timer(self):
        elapsed = int(time.time() - self.session_start)
        self.time_lbl.configure(text=f"⏱  {str(timedelta(seconds=elapsed))}"[:10])
        self.after(1000, self._tick_timer)

    # ══════════════════════════════════════════════
    #  CAMERA SYSTEM
    # ══════════════════════════════════════════════
    def _start(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(self.cam_idx, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.cam_idx)
        if not self.cap.isOpened():
            self.engine_lbl.configure(text="● CAMERA ERROR", text_color=C.RED)
            return
        for _ in range(3):
            self.cap.read()
        self.running = True
        self.paused  = False
        self.engine_lbl.configure(text="● 70-DIM ENGINE ACTIVE", text_color=C.GREEN)
        threading.Thread(target=self._worker, daemon=True).start()
        self._tick_timer()
        self._ui_loop()

    def _stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.engine_lbl.configure(text="● STANDBY", text_color=C.MUTED)

    # ──────────────────────────────────────────────
    #  WORKER THREAD
    # ──────────────────────────────────────────────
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

                if landmarks:
                    # Mirror skeleton
                    if self.mirror:
                        class _M:
                            __slots__ = ("x", "y")
                            def __init__(self, x, y): self.x, self.y = x, y
                        flipped = [[_M(1 - l.x, l.y) for l in hand] for hand in landmarks]
                    else:
                        flipped = landmarks

                    self.engine.draw_skeleton(disp, flipped, conf or 0.0)

                    # Mirror bbox to display space
                    if bbox:
                        bx1, by1, bx2, by2 = bbox
                        if self.mirror:
                            bx1, bx2 = w - bx2, w - bx1

                        col = (34, 197, 94)  if (conf or 0) >= C.CONF_GREEN else \
                              (245, 158, 11) if (conf or 0) >= C.CONF_AMBER else \
                              (239, 68, 68)

                        # Thin bounding box
                        cv2.rectangle(disp, (bx1, by1), (bx2, by2), col, 2, cv2.LINE_AA)

                        # Label above box
                        if char:
                            label = f" {char}  {int((conf or 0)*100)}% "
                            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
                            cv2.rectangle(disp, (bx1, max(0, by1 - 34)),
                                          (bx1 + tw + 4, by1), col, -1)
                            cv2.putText(disp, label, (bx1 + 2, max(24, by1 - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)

                        # ── CIRCULAR HOLD-ARC (fills clockwise around hand) ──
                        prog = self.hold_progress  # read shared float
                        if prog > 0.01:
                            cx = (bx1 + bx2) // 2
                            cy = (by1 + by2) // 2
                            r  = max(bx2 - bx1, by2 - by1) // 2 + 22

                            # Background dim ring
                            cv2.ellipse(disp, (cx, cy), (r, r), 0, 0, 360,
                                        (30, 40, 60), 3, cv2.LINE_AA)

                            # Filled arc: starts at top (-90°), sweeps clockwise
                            end_angle = -90 + int(360 * prog)
                            arc_col   = (34, 197, 94)  if prog < 0.75 else \
                                        (245, 158, 11) if prog < 0.90 else \
                                        (255, 255, 255)
                            cv2.ellipse(disp, (cx, cy), (r, r), 0, -90, end_angle,
                                        arc_col, 4, cv2.LINE_AA)

                else:
                    # No hand — ghost hint text
                    hint_text = "Show your hand to the camera"
                    (tw, _), _ = cv2.getTextSize(hint_text, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
                    cv2.putText(disp, hint_text,
                                ((w - tw) // 2, h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (70, 80, 100), 2, cv2.LINE_AA)

                # ── COMMIT FLASH OVERLAY (big letter fades in/out) ──────
                elapsed_flash = time.time() - self._flash_time
                if elapsed_flash < C.FLASH_DURATION and self._flash_char:
                    alpha = 0.78 * max(0.0, 1.0 - elapsed_flash / C.FLASH_DURATION)
                    fs    = 4.5
                    thick = 7
                    fc    = self._flash_char
                    (fw, fh), _ = cv2.getTextSize(fc, cv2.FONT_HERSHEY_DUPLEX, fs, thick)
                    fx = (w - fw) // 2
                    fy = (h + fh) // 2
                    overlay = disp.copy()
                    # Glow halo (slightly larger, dimmer)
                    cv2.putText(overlay, fc, (fx, fy), cv2.FONT_HERSHEY_DUPLEX,
                                fs + 0.3, (0, 100, 140), thick + 4, cv2.LINE_AA)
                    # Main letter
                    cv2.putText(overlay, fc, (fx, fy), cv2.FONT_HERSHEY_DUPLEX,
                                fs, (0, 212, 255), thick, cv2.LINE_AA)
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

    # ──────────────────────────────────────────────
    #  UI RENDER LOOP
    # ──────────────────────────────────────────────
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
                self.hand_badge.configure(text="✋  HAND DETECTED", text_color=C.GREEN)
            else:
                self.hand_badge.configure(text="✋  NO HAND", text_color=C.MUTED)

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

            # Confidence badge
            if conf and conf > 0:
                col = C.GREEN if conf >= C.CONF_GREEN else \
                      C.AMBER if conf >= C.CONF_AMBER else C.RED
                self.conf_lbl.configure(text=f"{int(conf*100)}%", text_color=col)
            else:
                self.conf_lbl.configure(text="--", text_color=C.MUTED)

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
                        progress = min(self.stable_frames / self.required_stable, 1.0)
                        self.hold_progress = progress
                        self.hold_bar.set(progress)

                        # Color hold bar based on progress
                        bar_col = C.GREEN if progress < 0.75 else \
                                  C.AMBER if progress < 0.90 else C.WHITE
                        self.hold_bar.configure(progress_color=bar_col)

                        if self.stable_frames >= self.required_stable:
                            # ── COMMIT ──────────────────────────────
                            self.textbox.insert("insert", top_char)
                            self.current_word  += top_char.lower()
                            self.total_letters += 1
                            self.committed      = True
                            self.letter_history.append(top_char)

                            # Trigger flash overlay on camera
                            self._flash_char = top_char
                            self._flash_time = time.time()

                            # Flash letter display white then back
                            self.letter_lbl.configure(text_color=C.WHITE)
                            self.after(150, lambda: self.letter_lbl.configure(text_color=letter_col))

                            self._refresh_suggestions()
                            self._refresh_stats()
                            self._refresh_history()
                else:
                    self.stable_frames = max(0, self.stable_frames - 1)
                    self.hold_progress = self.stable_frames / self.required_stable
                    self.hold_bar.set(self.hold_progress)
            else:
                # No predictions
                self.stable_char   = None
                self.stable_frames = 0
                self.committed     = False
                self.hold_progress = 0.0
                self.hold_bar.set(0)
                self.letter_lbl.configure(text="?", text_color=C.MUTED)
                self.hint_lbl.configure(text="Show a hand sign to begin")

            # Reset committed when hand leaves frame
            if not hand_present:
                self.committed = False

            # ── Render frame → canvas ───────────────────────────────
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
            if cw > 10 and ch > 10:
                rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (cw, ch), interpolation=cv2.INTER_LINEAR)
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

    # ══════════════════════════════════════════════
    #  CLOSE
    # ══════════════════════════════════════════════
    def _quit(self):
        self.running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        self.destroy()


# ─────────────────────────────────────────────────
if __name__ == "__main__":
    app = App()
    app.mainloop()
