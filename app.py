"""
Sign Language Translator — Studio Edition (v5.0)
Real-Time ASL Alphabet Recognition · Practice Mode · Interactive A–Y Guide
Developed by Charan  |  KMEC
"""

import os
import sys
import time
import json
import queue
import logging
import threading
import tkinter as tk
from collections import deque
from datetime import timedelta

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
logging.getLogger("absl").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)

import cv2
import customtkinter as ctk
from PIL import Image, ImageTk
from spellchecker import SpellChecker

from config import Config
from backend import (
    ASL_HINTS,
    PRACTICE_WORDS,
    TTS,
    SignEngine,
    Debouncer,
    load_asl_poses,
    render_pose_image,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE_DIR, "sessions"), exist_ok=True)

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class C:
    BG_APP     = "#03050b"
    BG_NAV     = "#070b14"
    BG_CARD    = "#0b1019"
    BG_CARD2   = "#111827"
    BG_BORDER  = "#1a2438"
    BG_INPUT   = "#050810"

    ACCENT     = "#00cfff"
    ACCENT_DIM = "#00445e"
    GREEN      = "#22c55e"
    AMBER      = "#f59e0b"
    RED        = "#ef4444"
    BLUE       = "#3b82f6"
    PURPLE     = "#8b5cf6"

    TEXT_HI    = "#f1f5f9"
    TEXT_MID   = "#94a3b8"
    TEXT_LO    = "#475569"

    CONF_GREEN = 0.70
    CONF_AMBER = 0.42
    FLASH_DUR  = 0.38

    MODEL_PATH = os.path.join(BASE_DIR, "model.p")
    TASK_PATH  = os.path.join(BASE_DIR, "hand_landmarker.task")


def check_startup_requirements(engine, model_path: str, task_path: str) -> str:
    """Return a clear user-facing error message if model or landmarker is missing."""
    issues = []
    if not os.path.exists(model_path) or getattr(engine, "model", None) is None:
        issues.append("model.p is missing or unreadable (run 'python train_model.py' to generate it)")
    if not os.path.exists(task_path) or getattr(engine, "detector", None) is None:
        issues.append("hand_landmarker.task is missing or unreadable (restore it to the project root)")
    return " | ".join(issues)


def open_camera(cam_idx: int, platform: str = None, video_capture=None):
    """Open webcam using CAP_DSHOW on Windows, falling back to default backend."""
    plat = sys.platform if platform is None else platform
    vc = cv2.VideoCapture if video_capture is None else video_capture
    cap = vc(cam_idx, cv2.CAP_DSHOW) if plat == "win32" else None
    if cap is None or not cap.isOpened():
        cap = vc(cam_idx)
    return cap


class App(ctk.CTk):
    VERSION = "5.0"

    def __init__(self, engine=None, camera_factory=None):
        super().__init__()
        self.cfg    = Config()
        self.engine = engine if engine is not None else SignEngine(C.MODEL_PATH, C.TASK_PATH)
        self._camera_factory = camera_factory or open_camera
        self.spell  = SpellChecker()
        self.poses  = load_asl_poses()
        self.debouncer = Debouncer(window=9, min_votes=5)

        self.title(f"Sign Language Translator Studio v{self.VERSION}  ·  KMEC")
        self.geometry("1280x740")
        self.minsize(1100, 680)
        self.configure(fg_color=C.BG_APP)

        # Camera & worker state
        self.cam_idx = int(self.cfg.get("camera_index"))
        self.cap     = None
        self.running = False
        self.paused  = False
        self.mirror  = bool(self.cfg.get("mirror"))
        self.fq      = queue.Queue(maxsize=1)

        # Recognition & session state
        self.current_word   = ""
        self.last_hand_time = time.time()
        self.auto_spaced    = False
        self.word_times     = []
        self.ema_conf       = 0.0
        self.session_start  = time.time()
        self.total_letters  = 0
        self.total_words    = 0
        self.letter_history = deque(maxlen=12)

        # Practice mode state
        self.practice_idx       = 0
        self.practice_pos       = 0
        self.practice_completed = 0
        self._practice_tiles    = []
        self._practice_pose_img = None

        # Guide state
        self._guide_imgs      = []
        self._guide_large_img = None

        # Shared render state
        self.hold_progress = 0.0
        self._flash_char   = ""
        self._flash_time   = 0.0
        self.fps           = 0.0
        self.last_time     = time.time()
        self._photo        = None
        self._img_id       = None
        self._pulse_ph     = 0
        self._timer_id     = None
        self._ui_id        = None
        self._toast_lbl    = None
        self.active_tab    = "translator"

        self._build_ui()
        self._bind_keys()
        self.protocol("WM_DELETE_WINDOW", self._quit)
        self.after(80, self._start)
        self.after(90, self._pulse_dot)

    # ════════════════════════════════════════════════════════════
    #  LAYOUT SHELL
    # ════════════════════════════════════════════════════════════
    def _build_ui(self):
        # Navbar
        nav = ctk.CTkFrame(self, fg_color=C.BG_NAV, height=56, corner_radius=0)
        nav.pack(fill="x", side="top")
        nav.pack_propagate(False)

        brand = ctk.CTkFrame(nav, fg_color="transparent")
        brand.pack(side="left", padx=20, fill="y")
        ctk.CTkLabel(
            brand, text="🖐  Sign Language Studio",
            font=("Inter", 16, "bold"), text_color=C.TEXT_HI,
        ).pack(side="left")
        ctk.CTkLabel(
            brand, text=f"  v{self.VERSION} · KMEC",
            font=("Consolas", 10), text_color=C.TEXT_LO,
        ).pack(side="left", pady=(3, 0))

        # Segmented tab bar
        tab_pill = ctk.CTkFrame(nav, fg_color=C.BG_APP, corner_radius=12,
                                border_width=1, border_color=C.BG_BORDER)
        tab_pill.pack(side="left", padx=40, pady=10)

        self.tab_btns = {}
        for key, label in [
            ("translator", "🎥  Translator"),
            ("practice",   "🎯  Practice"),
            ("guide",      "📖  ASL Guide"),
            ("settings",   "⚙  Settings"),
        ]:
            btn = ctk.CTkButton(
                tab_pill, text=label, width=124, height=32, corner_radius=9,
                font=("Inter", 11, "bold"),
                command=lambda k=key: self._switch_tab(k),
            )
            btn.pack(side="left", padx=3, pady=3)
            self.tab_btns[key] = btn

        self.nav_status = ctk.CTkLabel(
            nav, text="⬤  LOADING",
            font=("Consolas", 11, "bold"), text_color=C.TEXT_MID,
        )
        self.nav_status.pack(side="right", padx=22)

        ctk.CTkFrame(self, fg_color=C.BG_BORDER, height=1, corner_radius=0).pack(fill="x")

        self.error_banner = ctk.CTkLabel(
            self, text="", fg_color="#7f1d1d", text_color="#fecaca",
            font=("Inter", 12, "bold"), height=34, corner_radius=0,
        )

        # Body container
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.pack(fill="both", expand=True)

        # Bottom Status Bar (Camera, Model, Platform/TTS)
        self.status_bar = ctk.CTkFrame(
            self, fg_color=C.BG_NAV, height=28, corner_radius=0,
            border_width=1, border_color=C.BG_BORDER,
        )
        self.status_bar.pack(side="bottom", fill="x")
        self.status_bar.pack_propagate(False)
        self.sb_cam_lbl = ctk.CTkLabel(
            self.status_bar, text="CAM: LOADING", font=("Consolas", 10, "bold"), text_color=C.TEXT_MID,
        )
        self.sb_cam_lbl.pack(side="left", padx=(16, 18))
        self.sb_model_lbl = ctk.CTkLabel(
            self.status_bar, text="MODEL: CHECKING", font=("Consolas", 10, "bold"), text_color=C.TEXT_MID,
        )
        self.sb_model_lbl.pack(side="left", padx=(0, 18))
        self.sb_tts_lbl = ctk.CTkLabel(
            self.status_bar, text="TTS: CHECKING", font=("Consolas", 10, "bold"), text_color=C.TEXT_MID,
        )
        self.sb_tts_lbl.pack(side="right", padx=16)

        # Shared Camera Workspace (used by Translator & Practice)
        self.cam_workspace = ctk.CTkFrame(self.body, fg_color="transparent")
        self._build_camera_pane(self.cam_workspace)

        self.right_host = ctk.CTkFrame(self.cam_workspace, fg_color="transparent", width=520)
        self.right_host.pack(side="right", fill="y", padx=(6, 14), pady=14)
        self.right_host.pack_propagate(False)

        self.translator_panel = ctk.CTkFrame(self.right_host, fg_color="transparent")
        self.practice_panel   = ctk.CTkFrame(self.right_host, fg_color="transparent")
        self._build_translator_panel(self.translator_panel)
        self._build_practice_panel(self.practice_panel)

        # Full-screen Guide & Settings views
        self.guide_view    = ctk.CTkFrame(self.body, fg_color="transparent")
        self.settings_view = ctk.CTkFrame(self.body, fg_color="transparent")
        self._build_guide_view(self.guide_view)
        self._build_settings_view(self.settings_view)

        self._switch_tab("translator")
        self.update_status(cam_state="LOADING", model_ready=bool(self.engine.ready))

    def _switch_tab(self, key: str):
        self.active_tab = key
        for k, btn in self.tab_btns.items():
            if k == key:
                btn.configure(fg_color=C.ACCENT, text_color="#000000", hover_color=C.ACCENT)
            else:
                btn.configure(fg_color="transparent", text_color=C.TEXT_MID, hover_color=C.BG_CARD2)

        # Hide all top-level views
        self.cam_workspace.pack_forget()
        self.guide_view.pack_forget()
        self.settings_view.pack_forget()
        self.translator_panel.pack_forget()
        self.practice_panel.pack_forget()

        if key in ("translator", "practice"):
            self.cam_workspace.pack(fill="both", expand=True)
            if key == "translator":
                self.translator_panel.pack(fill="both", expand=True)
            else:
                self.practice_panel.pack(fill="both", expand=True)
                self._refresh_practice_ui()
        elif key == "guide":
            self.guide_view.pack(fill="both", expand=True, padx=18, pady=16)
        elif key == "settings":
            self.settings_view.pack(fill="both", expand=True, padx=18, pady=16)

    # ════════════════════════════════════════════════════════════
    #  SHARED CAMERA PANE
    # ════════════════════════════════════════════════════════════
    def _build_camera_pane(self, parent):
        left = ctk.CTkFrame(parent, fg_color="transparent")
        left.pack(side="left", fill="both", expand=True, padx=(14, 6), pady=14)

        hdr = ctk.CTkFrame(left, fg_color="transparent", height=32)
        hdr.pack(fill="x")

        ctk.CTkLabel(hdr, text="●  LIVE CAMERA",
                     font=("Consolas", 12, "bold"), text_color=C.GREEN).pack(side="left")

        self.hand_badge = ctk.CTkLabel(hdr, text="✋ NO HAND",
                                       font=("Consolas", 10, "bold"), text_color=C.TEXT_LO)
        self.hand_badge.pack(side="left", padx=14)

        self.lat_lbl = ctk.CTkLabel(hdr, text="LAT: -- ms",
                                    font=("Consolas", 10), text_color=C.TEXT_LO)
        self.lat_lbl.pack(side="right")

        self.fps_lbl = ctk.CTkLabel(hdr, text="FPS: --",
                                    font=("Consolas", 10), text_color=C.TEXT_LO)
        self.fps_lbl.pack(side="right", padx=12)

        cam_card = ctk.CTkFrame(left, fg_color="#000000", corner_radius=16,
                                border_width=1, border_color=C.BG_BORDER)
        cam_card.pack(fill="both", expand=True, pady=(8, 0))

        self.canvas = tk.Canvas(cam_card, bg="#000000", highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True, padx=3, pady=3)

        ctrl = ctk.CTkFrame(left, fg_color="transparent", height=38)
        ctrl.pack(fill="x", pady=(8, 0))

        self.pause_btn = ctk.CTkButton(
            ctrl, text="⏸  PAUSE", width=104, height=30, corner_radius=8,
            fg_color=C.BG_CARD2, hover_color=C.BG_BORDER,
            font=("Inter", 11, "bold"), text_color=C.TEXT_HI, command=self._toggle_pause,
        )
        self.pause_btn.pack(side="left", padx=4)

        ctk.CTkButton(
            ctrl, text="🔀  SWITCH CAM", width=120, height=30, corner_radius=8,
            fg_color=C.BG_CARD2, hover_color=C.BG_BORDER,
            font=("Inter", 11, "bold"), text_color=C.TEXT_HI, command=self._switch_cam,
        ).pack(side="left", padx=4)

        self.mirror_chk = ctk.CTkCheckBox(
            ctrl, text="Mirror", font=("Inter", 12), text_color=C.TEXT_HI,
            command=self._toggle_mirror, fg_color=C.ACCENT, hover_color=C.ACCENT,
        )
        if self.mirror:
            self.mirror_chk.select()
        self.mirror_chk.pack(side="left", padx=12)

        self.autospace_chk = ctk.CTkCheckBox(
            ctrl, text="Auto-Space", font=("Inter", 12), text_color=C.TEXT_HI,
            command=self._toggle_autospace, fg_color=C.GREEN, hover_color=C.GREEN,
        )
        if self.cfg.get("auto_space"):
            self.autospace_chk.select()
        self.autospace_chk.pack(side="left", padx=4)

        self.time_lbl = ctk.CTkLabel(
            ctrl, text="⏱  0:00", font=("Consolas", 11, "bold"), text_color=C.TEXT_MID,
        )
        self.time_lbl.pack(side="right", padx=8)

    # ════════════════════════════════════════════════════════════
    #  VIEW 1: TRANSLATOR PANEL
    # ════════════════════════════════════════════════════════════
    def _build_translator_panel(self, parent):
        # Card 1: Active Sign Instrument Cluster
        sc = ctk.CTkFrame(parent, fg_color=C.BG_CARD, corner_radius=20,
                          border_width=1, border_color=C.BG_BORDER)
        sc.pack(fill="x")

        sh = ctk.CTkFrame(sc, fg_color="transparent")
        sh.pack(fill="x", padx=18, pady=(12, 0))
        ctk.CTkLabel(sh, text="ACTIVE SIGN",
                     font=("Consolas", 10, "bold"), text_color=C.ACCENT).pack(side="left")
        self.conf_lbl = ctk.CTkLabel(sh, text="-- %",
                                     font=("Consolas", 11, "bold"), text_color=C.TEXT_LO)
        self.conf_lbl.pack(side="right")

        # Canvas Circular Confidence Gauge + Giant Letter + Confidence Bar
        self.gauge_canvas = tk.Canvas(
            sc, width=124, height=124, bg=C.BG_CARD, highlightthickness=0, bd=0,
        )
        self.gauge_canvas.pack(pady=(2, 2))
        self.gauge_bg_arc = self.gauge_canvas.create_oval(
            10, 10, 114, 114, outline="#162033", width=6,
        )
        self.gauge_fg_arc = self.gauge_canvas.create_arc(
            10, 10, 114, 114, start=90, extent=0, style="arc",
            outline=C.ACCENT, width=6,
        )
        self.gauge_letter = self.gauge_canvas.create_text(
            62, 62, text="?", fill=C.TEXT_LO, font=("Inter", 50, "bold"),
        )

        self.conf_bar = ctk.CTkProgressBar(
            sc, height=6, fg_color="#06080f", progress_color=C.ACCENT, corner_radius=3,
        )
        self.conf_bar.set(0)
        self.conf_bar.pack(fill="x", padx=24, pady=(2, 4))

        self.hint_lbl = ctk.CTkLabel(
            sc, text="Show a hand sign to begin",
            font=("Inter", 11), text_color=C.TEXT_MID,
        )
        self.hint_lbl.pack(pady=(0, 4))

        self.hold_bar = ctk.CTkProgressBar(
            sc, height=7, fg_color="#06080f", progress_color=C.ACCENT, corner_radius=4,
        )
        self.hold_bar.set(0)
        self.hold_bar.pack(fill="x", padx=24, pady=(0, 8))

        # Top-3 Probability Spectrum
        spec = ctk.CTkFrame(sc, fg_color="transparent")
        spec.pack(fill="x", padx=18, pady=(0, 12))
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

        # Card 2: Translation Studio
        tc = ctk.CTkFrame(parent, fg_color=C.BG_CARD, corner_radius=20,
                          border_width=1, border_color=C.BG_BORDER)
        tc.pack(fill="both", expand=True, pady=(12, 0))

        th = ctk.CTkFrame(tc, fg_color="transparent")
        th.pack(fill="x", padx=18, pady=(12, 4))
        ctk.CTkLabel(th, text="TRANSLATION",
                     font=("Consolas", 10, "bold"), text_color=C.ACCENT).pack(side="left")
        self.stat_lbl = ctk.CTkLabel(th, text="0 letters  ·  0 words  ·  0 WPM",
                                     font=("Consolas", 9), text_color=C.TEXT_LO)
        self.stat_lbl.pack(side="right")

        ctk.CTkLabel(tc, text="SUGGESTIONS", font=("Consolas", 9, "bold"),
                     text_color=C.TEXT_LO).pack(anchor="w", padx=18)
        self.sug_strip = ctk.CTkFrame(tc, fg_color="transparent", height=26)
        self.sug_strip.pack(fill="x", padx=14, pady=(2, 2))
        ctk.CTkLabel(
            self.sug_strip, text="Sign letters to see word suggestions",
            font=("Inter", 10), text_color=C.TEXT_LO,
        ).pack(side="left", padx=4)

        ctk.CTkLabel(tc, text="RECENT SIGNS", font=("Consolas", 10, "bold"),
                     text_color=C.TEXT_LO).pack(anchor="w", padx=18)
        self.hist_strip = ctk.CTkFrame(tc, fg_color="transparent", height=26)
        self.hist_strip.pack(fill="x", padx=14, pady=(2, 4))
        ctk.CTkLabel(
            self.hist_strip, text="Committed letters appear here",
            font=("Inter", 10), text_color=C.TEXT_LO,
        ).pack(side="left", padx=4)

        self.textbox = ctk.CTkTextbox(
            tc, font=("Inter", 20, "bold"), fg_color=C.BG_INPUT,
            text_color=C.ACCENT, corner_radius=12, border_width=1,
            border_color=C.BG_BORDER, wrap="word", height=48,
            scrollbar_button_color=C.BG_BORDER,
        )
        self.textbox.pack(fill="both", expand=True, padx=14, pady=(0, 4))

        br = ctk.CTkFrame(tc, fg_color="transparent")
        br.pack(fill="x", padx=14, pady=(0, 4))

        def _btn(text, cmd, fg, tc_=None, w=74):
            return ctk.CTkButton(
                br, text=text, width=w, height=32, corner_radius=9,
                fg_color=fg, hover_color=C.BG_BORDER,
                font=("Inter", 10, "bold"), text_color=tc_ or C.TEXT_HI, command=cmd,
            )

        _btn("SPACE ␣",   self._space,  C.BG_CARD2).pack(side="left", padx=2)
        _btn("DELETE ⌫",  self._bksp,   C.BG_CARD2).pack(side="left", padx=2)
        _btn("SPEAK 🔊",  self._speak,  C.ACCENT, "#000").pack(side="left", padx=2)
        _btn("COPY 📋",   self._copy,   C.BLUE).pack(side="left", padx=2)
        _btn("EXPORT 💾", self._export, C.PURPLE).pack(side="left", padx=2)
        _btn("CLEAR",     self._clear,  C.RED).pack(side="right", padx=2)

        self.shortcut_hint = ctk.CTkLabel(
            tc,
            text="Shortcuts: Space · Backspace · Enter (Speak) · Tab (Copy) · Esc (Clear)",
            font=("Consolas", 10), text_color=C.TEXT_MID,
        )
        self.shortcut_hint.pack(anchor="w", padx=18, pady=(0, 8))

    # ════════════════════════════════════════════════════════════
    #  VIEW 2: PRACTICE MODE PANEL
    # ════════════════════════════════════════════════════════════
    def _build_practice_panel(self, parent):
        card = ctk.CTkFrame(parent, fg_color=C.BG_CARD, corner_radius=20,
                            border_width=1, border_color=C.BG_BORDER)
        card.pack(fill="both", expand=True)

        hdr = ctk.CTkFrame(card, fg_color="transparent")
        hdr.pack(fill="x", padx=20, pady=(16, 4))
        ctk.CTkLabel(hdr, text="GUIDED PRACTICE CHALLENGE",
                     font=("Consolas", 10, "bold"), text_color=C.ACCENT).pack(side="left")
        self.prac_score_lbl = ctk.CTkLabel(hdr, text="0 words completed",
                                           font=("Consolas", 10, "bold"), text_color=C.GREEN)
        self.prac_score_lbl.pack(side="right")

        ctk.CTkLabel(card, text="Spell the word below using ASL signs:",
                     font=("Inter", 12), text_color=C.TEXT_MID).pack(anchor="w", padx=20, pady=(4, 10))

        self.prac_tiles_frame = ctk.CTkFrame(card, fg_color="transparent")
        self.prac_tiles_frame.pack(fill="x", padx=20, pady=(4, 12))

        self.prac_prog = ctk.CTkProgressBar(card, height=8, fg_color=C.BG_INPUT,
                                            progress_color=C.GREEN, corner_radius=4)
        self.prac_prog.set(0)
        self.prac_prog.pack(fill="x", padx=20, pady=(0, 14))

        # Target sign diagram box
        pose_box = ctk.CTkFrame(card, fg_color=C.BG_INPUT, corner_radius=16,
                                border_width=1, border_color=C.BG_BORDER)
        pose_box.pack(fill="both", expand=True, padx=20, pady=(0, 14))

        self.prac_target_lbl = ctk.CTkLabel(pose_box, text="TARGET: H",
                                            font=("Inter", 18, "bold"), text_color=C.ACCENT)
        self.prac_target_lbl.pack(pady=(14, 4))

        self.prac_pose_lbl = ctk.CTkLabel(pose_box, text="")
        self.prac_pose_lbl.pack(pady=6)

        self.prac_hint_lbl = ctk.CTkLabel(pose_box, text="",
                                          font=("Inter", 13), text_color=C.TEXT_HI)
        self.prac_hint_lbl.pack(pady=(4, 6))

        self.prac_hold_bar = ctk.CTkProgressBar(pose_box, height=8, width=260,
                                                fg_color=C.BG_CARD2, progress_color=C.ACCENT)
        self.prac_hold_bar.set(0)
        self.prac_hold_bar.pack(pady=(4, 14))

        btns = ctk.CTkFrame(card, fg_color="transparent")
        btns.pack(fill="x", padx=20, pady=(0, 16))
        ctk.CTkButton(btns, text="🔊 SPEAK WORD", width=130, height=36, corner_radius=10,
                      fg_color=C.ACCENT, text_color="#000", font=("Inter", 11, "bold"),
                      command=self._practice_speak).pack(side="left", padx=4)
        ctk.CTkButton(btns, text="⏭  NEXT WORD", width=130, height=36, corner_radius=10,
                      fg_color=C.BG_CARD2, hover_color=C.BG_BORDER, font=("Inter", 11, "bold"),
                      command=self._practice_next).pack(side="left", padx=4)
        ctk.CTkButton(btns, text="↺  RESET", width=95, height=36, corner_radius=10,
                      fg_color=C.RED, font=("Inter", 11, "bold"),
                      command=self._practice_reset).pack(side="right", padx=4)

    def _refresh_practice_ui(self):
        word = PRACTICE_WORDS[self.practice_idx % len(PRACTICE_WORDS)]
        for w in self.prac_tiles_frame.winfo_children():
            w.destroy()

        for i, ch in enumerate(word):
            if i < self.practice_pos:
                fg, tc = C.GREEN, "#000000"
            elif i == self.practice_pos:
                fg, tc = C.ACCENT, "#000000"
            else:
                fg, tc = C.BG_CARD2, C.TEXT_MID

            ctk.CTkLabel(
                self.prac_tiles_frame, text=ch, width=52, height=58,
                corner_radius=12, fg_color=fg, text_color=tc,
                font=("Inter", 26, "bold"),
            ).pack(side="left", padx=5)

        self.prac_prog.set(self.practice_pos / max(1, len(word)))
        self.prac_score_lbl.configure(text=f"{self.practice_completed} words completed")

        target = word[min(self.practice_pos, len(word) - 1)]
        self.prac_target_lbl.configure(text=f"TARGET SIGN:  {target}")
        self.prac_hint_lbl.configure(text=ASL_HINTS.get(target, ""))

        pts = self.poses.get(target)
        pil = render_pose_image(pts, size=220, bg_bgr=(5, 8, 16))
        self._practice_pose_img = ctk.CTkImage(light_image=pil, dark_image=pil, size=(220, 220))
        self.prac_pose_lbl.configure(image=self._practice_pose_img)

    def _practice_next(self):
        self.practice_idx = (self.practice_idx + 1) % len(PRACTICE_WORDS)
        self.practice_pos = 0
        self.debouncer.reset()
        self._refresh_practice_ui()

    def _practice_reset(self):
        self.practice_pos = 0
        self.debouncer.reset()
        self._refresh_practice_ui()

    def _practice_speak(self):
        word = PRACTICE_WORDS[self.practice_idx % len(PRACTICE_WORDS)]
        TTS.speak(word)

    # ════════════════════════════════════════════════════════════
    #  VIEW 3: INTERACTIVE ASL GUIDE (A–Y)
    # ════════════════════════════════════════════════════════════
    def _build_guide_view(self, parent):
        left = ctk.CTkFrame(parent, fg_color=C.BG_CARD, corner_radius=20,
                            border_width=1, border_color=C.BG_BORDER)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))

        ctk.CTkLabel(
            left, text="ASL ALPHABET REFERENCE (24 STATIC SIGNS · CLICK ANY SIGN)",
            font=("Consolas", 11, "bold"), text_color=C.ACCENT,
        ).pack(anchor="w", padx=20, pady=(16, 8))

        grid = ctk.CTkScrollableFrame(left, fg_color="transparent")
        grid.pack(fill="both", expand=True, padx=14, pady=(0, 14))

        letters = sorted(self.poses.keys()) if self.poses else sorted(ASL_HINTS.keys())
        cols = 6
        for idx, letter in enumerate(letters):
            r, c = divmod(idx, cols)
            pts = self.poses.get(letter)
            pil = render_pose_image(pts, size=96, bg_bgr=(17, 24, 39))
            img = ctk.CTkImage(light_image=pil, dark_image=pil, size=(84, 84))
            self._guide_imgs.append(img)

            tile = ctk.CTkButton(
                grid, text=letter, image=img, compound="top",
                width=128, height=126, corner_radius=14,
                fg_color=C.BG_CARD2, hover_color="#1e293b",
                border_width=1, border_color=C.BG_BORDER,
                font=("Inter", 16, "bold"), text_color=C.TEXT_HI,
                command=lambda ch=letter: self._select_guide_letter(ch),
            )
            tile.grid(row=r, column=c, padx=6, pady=6, sticky="nsew")

        # Detail Inspector (Right)
        right = ctk.CTkFrame(parent, fg_color=C.BG_CARD, corner_radius=20,
                             border_width=1, border_color=C.BG_BORDER, width=420)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        ctk.CTkLabel(right, text="SIGN INSPECTOR",
                     font=("Consolas", 10, "bold"), text_color=C.ACCENT).pack(pady=(22, 6))
        self.guide_title = ctk.CTkLabel(right, text="A",
                                        font=("Inter", 56, "bold"), text_color=C.TEXT_HI)
        self.guide_title.pack()
        self.guide_img_lbl = ctk.CTkLabel(right, text="")
        self.guide_img_lbl.pack(pady=14)
        self.guide_hint = ctk.CTkLabel(right, text="", font=("Inter", 14),
                                       text_color=C.TEXT_MID, wraplength=340)
        self.guide_hint.pack(pady=10)
        ctk.CTkButton(
            right, text="🔊  PRONOUNCE LETTER", width=200, height=38, corner_radius=10,
            fg_color=C.ACCENT, text_color="#000", font=("Inter", 12, "bold"),
            command=lambda: TTS.speak(self.guide_title.cget("text")),
        ).pack(pady=16)

        self._select_guide_letter("A")

    def _select_guide_letter(self, letter: str):
        self.guide_title.configure(text=letter)
        self.guide_hint.configure(text=ASL_HINTS.get(letter, ""))
        pts = self.poses.get(letter)
        pil = render_pose_image(pts, size=260, bg_bgr=(11, 16, 25))
        self._guide_large_img = ctk.CTkImage(light_image=pil, dark_image=pil, size=(260, 260))
        self.guide_img_lbl.configure(image=self._guide_large_img)

    # ════════════════════════════════════════════════════════════
    #  VIEW 4: SETTINGS
    # ════════════════════════════════════════════════════════════
    def _build_settings_view(self, parent):
        wrap = ctk.CTkFrame(parent, fg_color=C.BG_CARD, corner_radius=20,
                            border_width=1, border_color=C.BG_BORDER)
        wrap.pack(fill="both", expand=True)

        ctk.CTkLabel(wrap, text="ENGINE & UX SETTINGS (SAVED AUTOMATICALLY)",
                     font=("Consolas", 12, "bold"), text_color=C.ACCENT).pack(anchor="w", padx=28, pady=(24, 16))

        def _slider_row(title, desc, frm, to, steps, key, fmt):
            row = ctk.CTkFrame(wrap, fg_color=C.BG_INPUT, corner_radius=14,
                               border_width=1, border_color=C.BG_BORDER)
            row.pack(fill="x", padx=28, pady=8)
            info = ctk.CTkFrame(row, fg_color="transparent")
            info.pack(side="left", padx=18, pady=14)
            ctk.CTkLabel(info, text=title, font=("Inter", 14, "bold"),
                         text_color=C.TEXT_HI).pack(anchor="w")
            ctk.CTkLabel(info, text=desc, font=("Inter", 11),
                         text_color=C.TEXT_MID).pack(anchor="w")

            val_lbl = ctk.CTkLabel(row, text=fmt(self.cfg.get(key)), width=75,
                                   font=("Consolas", 13, "bold"), text_color=C.ACCENT)
            val_lbl.pack(side="right", padx=18)

            def _on_chg(v, k=key, lbl=val_lbl, f=fmt):
                val = int(round(v)) if isinstance(self.cfg.get(k), int) else round(float(v), 2)
                self.cfg.set(k, val)
                lbl.configure(text=f(val))

            s = ctk.CTkSlider(row, from_=frm, to=to, number_of_steps=steps, width=220,
                              button_color=C.ACCENT, progress_color=C.ACCENT_DIM, command=_on_chg)
            s.set(float(self.cfg.get(key)))
            s.pack(side="right", padx=12)
            return s, val_lbl

        self.set_hold_slider, self.set_hold_lbl = _slider_row(
            "Hold Speed (Frames to Commit)",
            "Lower = faster typing, Higher = fewer accidental commits",
            4, 20, 16, "hold_frames", lambda v: f"{int(v)} fr",
        )
        self.set_conf_slider, self.set_conf_lbl = _slider_row(
            "Minimum Commit Confidence",
            "Signs below this confidence threshold won't commit",
            0.30, 0.90, 12, "min_confidence", lambda v: f"{int(v*100)}%",
        )
        self.set_rep_slider, self.set_rep_lbl = _slider_row(
            "Double-Letter Repeat Cooldown",
            "Seconds to hold same sign to type double letters (e.g. HELLO). 0 = off",
            0.0, 2.5, 10, "repeat_cooldown", lambda v: "OFF" if v == 0 else f"{v:.1f}s",
        )
        self.set_space_slider, self.set_space_lbl = _slider_row(
            "Auto-Space Delay",
            "Seconds with no hand in frame before inserting a space",
            0.6, 3.0, 12, "auto_space_delay", lambda v: f"{v:.1f}s",
        )

        ctk.CTkButton(
            wrap, text="↺  RESET DEFAULTS", width=180, height=38, corner_radius=10,
            fg_color=C.RED, font=("Inter", 12, "bold"), command=self._reset_settings,
        ).pack(anchor="w", padx=28, pady=20)

    def _reset_settings(self):
        self.cfg.reset()
        self.set_hold_slider.set(self.cfg.get("hold_frames"))
        self.set_hold_lbl.configure(text=f"{int(self.cfg.get('hold_frames'))} fr")
        self.set_conf_slider.set(self.cfg.get("min_confidence"))
        self.set_conf_lbl.configure(text=f"{int(self.cfg.get('min_confidence')*100)}%")
        self.set_rep_slider.set(self.cfg.get("repeat_cooldown"))
        self.set_rep_lbl.configure(text=f"{self.cfg.get('repeat_cooldown'):.1f}s")
        self.set_space_slider.set(self.cfg.get("auto_space_delay"))
        self.set_space_lbl.configure(text=f"{self.cfg.get('auto_space_delay'):.1f}s")
        self._toast("Settings reset to defaults", C.ACCENT)

    # ════════════════════════════════════════════════════════════
    #  KEYBOARD SHORTCUTS & TOASTS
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

    def _pulse_dot(self):
        self._pulse_ph = (self._pulse_ph + 1) % 28
        b = abs(14 - self._pulse_ph) / 14.0
        if self.running and not self.paused:
            r, g, bl = int(34 + 66 * b), int(197 + 58 * b), int(94 + 26 * b)
            self.nav_status.configure(text="⬤  LIVE", text_color=f"#{r:02x}{g:02x}{bl:02x}")
        elif self.paused:
            self.nav_status.configure(text="⏸  PAUSED", text_color=C.AMBER)
        else:
            self.nav_status.configure(text="⬤  LOADING", text_color=C.TEXT_LO)
        self.after(80, self._pulse_dot)

    def _toast(self, msg: str, color=None, dur=1600):
        if self._toast_lbl:
            try:
                self._toast_lbl.destroy()
            except Exception:
                pass
        lbl = ctk.CTkLabel(
            self, text=f"  {msg}  ", font=("Inter", 11, "bold"),
            fg_color=color or C.GREEN, text_color="#000000", corner_radius=20,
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
    #  CONTROLS & TEXT ACTIONS
    # ════════════════════════════════════════════════════════════
    def _toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.configure(text="▶  RESUME" if self.paused else "⏸  PAUSE")
        self.update_status(cam_state="PAUSED" if self.paused else "LIVE")

    def _toggle_mirror(self):
        self.mirror = self.mirror_chk.get() == 1
        self.cfg.set("mirror", self.mirror)

    def _toggle_autospace(self):
        self.cfg.set("auto_space", self.autospace_chk.get() == 1)

    def _switch_cam(self):
        self.cam_idx = 1 - self.cam_idx
        self.cfg.set("camera_index", self.cam_idx)
        self._stop()
        self.after(300, self._start)

    def _space(self):
        self.textbox.insert("insert", " ")
        if self.current_word:
            self.total_words += 1
            self.word_times.append(time.time())
        self.current_word = ""
        self._refresh_sug()
        self._refresh_stats()

    def _bksp(self):
        if self.textbox.get("1.0", "end-1c"):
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
        stamp = time.strftime("%Y%m%d_%H%M%S")
        payload = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_sec": int(time.time() - self.session_start),
            "letters": self.total_letters,
            "words": self.total_words,
            "wpm": self._wpm(),
            "text": txt,
        }
        path = os.path.join(BASE_DIR, "sessions", f"session_{stamp}.json")
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            self._toast(f"Saved: session_{stamp}.json 💾", C.PURPLE)
        except Exception:
            self._toast("Export failed", C.RED)

    def _refresh_sug(self):
        for w in self.sug_strip.winfo_children():
            w.destroy()
        prefix = self.current_word.lower()
        if not prefix:
            return
        matches = sorted(
            [w for w in self.spell.word_frequency.keys() if w.startswith(prefix)],
            key=lambda x: self.spell.word_frequency[x], reverse=True,
        )[:4]
        if not matches:
            cands = self.spell.candidates(prefix)
            matches = list(cands)[:4] if cands else []
        for word in matches:
            ctk.CTkButton(
                self.sug_strip, text=word.upper(), width=90, height=26,
                corner_radius=12, fg_color="#101828", hover_color=C.ACCENT,
                text_color=C.TEXT_HI, font=("Inter", 10, "bold"),
                command=lambda w=word: self._apply_sug(w),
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

    def _refresh_history(self):
        for w in self.hist_strip.winfo_children():
            w.destroy()
        for ch in self.letter_history:
            ctk.CTkLabel(
                self.hist_strip, text=ch, width=26, height=26, corner_radius=7,
                fg_color="#0a1428", font=("Inter", 12, "bold"), text_color=C.ACCENT,
            ).pack(side="left", padx=2)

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
        self._refresh_stats()
        if self.running:
            self._timer_id = self.after(1000, self._tick_timer)
        else:
            self._timer_id = None

    # ════════════════════════════════════════════════════════════
    #  CAMERA & INFERENCE LOOP
    # ════════════════════════════════════════════════════════════
    def update_status(self, cam_state: str = None, model_ready: bool = None, platform: str = None):
        """Update bottom status bar indicators for camera, model, and TTS platform."""
        if cam_state is not None:
            cam_colors = {"LIVE": C.GREEN, "PAUSED": C.AMBER, "ERROR": C.RED, "LOADING": C.TEXT_MID}
            self.sb_cam_lbl.configure(
                text=f"CAM: {cam_state}",
                text_color=cam_colors.get(cam_state, C.TEXT_MID),
            )
        if model_ready is not None:
            self.sb_model_lbl.configure(
                text="MODEL: READY" if model_ready else "MODEL: MISSING",
                text_color=C.GREEN if model_ready else C.RED,
            )
        plat = sys.platform if platform is None else platform
        if plat == "win32":
            self.sb_tts_lbl.configure(text="TTS: Windows SAPI (win32)", text_color=C.ACCENT)
        else:
            self.sb_tts_lbl.configure(text=f"TTS: Disabled ({plat})", text_color=C.TEXT_LO)

    def update_prediction_display(self, disp_char, conf: float, prog: float, note: str, top3=None):
        """Update active sign letter, confidence percentage/bar, hold progress, and top-3 spectrum."""
        ec = max(0.0, min(1.0, float(conf or 0.0)))
        col = C.GREEN if ec >= C.CONF_GREEN else C.AMBER if ec >= C.CONF_AMBER else C.RED
        self.conf_lbl.configure(
            text=f"{int(ec * 100)} %" if ec > 0.02 else "-- %",
            text_color=col if ec > 0.02 else C.TEXT_LO,
        )
        self.conf_bar.set(ec)
        self.conf_bar.configure(progress_color=col if ec > 0.02 else C.TEXT_LO)

        if top3 and len(top3) == 3:
            for i, (c, p) in enumerate(top3):
                lbl, bar, pct = self.spec_rows[i]
                lbl.configure(text=f"#{i+1}  {c}", text_color=C.ACCENT if i == 0 else C.TEXT_MID)
                bar.set(p)
                pct.configure(text=f"{int(p * 100)}%")
        elif top3 is not None:
            for lbl, bar, pct in self.spec_rows:
                lbl.configure(text="# --", text_color=C.TEXT_LO)
                bar.set(0)
                pct.configure(text="0%")

        if disp_char:
            self.gauge_canvas.itemconfig(self.gauge_letter, text=disp_char, fill=col)
            self.gauge_canvas.itemconfig(self.gauge_fg_arc, extent=-int(360 * max(0.02, ec)), outline=col)
        else:
            self.gauge_canvas.itemconfig(self.gauge_letter, text="?", fill=C.TEXT_LO)
            self.gauge_canvas.itemconfig(self.gauge_fg_arc, extent=0)

        self.hint_lbl.configure(text=note)
        self.hold_bar.set(prog)
        self.hold_bar.configure(progress_color=C.GREEN if prog < 0.75 else C.AMBER if prog < 0.90 else C.TEXT_HI)

    def _show_error_banner(self, msg: str):
        logger.error(msg)
        self.error_banner.configure(text=f"⚠  {msg}")
        self.error_banner.pack(fill="x", before=self.body)

    def _start(self):
        if self.running:
            return
        startup_err = check_startup_requirements(self.engine, C.MODEL_PATH, C.TASK_PATH)
        if startup_err:
            self._show_error_banner(startup_err)
            self.nav_status.configure(text="● ENGINE ERROR", text_color=C.RED)
            self.update_status(cam_state="ERROR", model_ready=False)
            return
        self.cap = self._camera_factory(self.cam_idx)
        if not self.cap.isOpened():
            self._show_error_banner(
                "Webcam not found or busy — connect a camera, close other apps using it, or click SWITCH CAM."
            )
            self.nav_status.configure(text="● CAM ERROR", text_color=C.RED)
            self.update_status(cam_state="ERROR", model_ready=True)
            return
        for _ in range(3):
            self.cap.read()
        self.running = True
        self.paused = False
        self.update_status(cam_state="LIVE", model_ready=True)
        threading.Thread(target=self._worker, daemon=True).start()
        self._tick_timer()
        self._ui_loop()

    def _stop(self):
        self.running = False
        for aid in (self._timer_id, self._ui_id):
            if aid is not None:
                try:
                    self.after_cancel(aid)
                except tk.TclError as exc:
                    logger.debug("after_cancel ignored: %s", exc)
        self._timer_id = None
        self._ui_id = None
        if self.cap:
            self.cap.release()
            self.cap = None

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

                # Corner brackets
                for x, y, dx, dy in [(8,8,1,1),(w-8,8,-1,1),(8,h-8,1,-1),(w-8,h-8,-1,-1)]:
                    cv2.line(disp, (x, y), (x + dx * 28, y), (0, 160, 200), 2, cv2.LINE_AA)
                    cv2.line(disp, (x, y), (x, y + dy * 28), (0, 160, 200), 2, cv2.LINE_AA)

                cv2.putText(disp, time.strftime("LIVE  %H:%M:%S"), (w - 175, h - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 110, 135), 1, cv2.LINE_AA)

                if landmarks:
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

                        col = (34, 197, 94) if (conf or 0) >= C.CONF_GREEN else \
                              (245, 158, 11) if (conf or 0) >= C.CONF_AMBER else (239, 68, 68)
                        cv2.rectangle(disp, (bx1, by1), (bx2, by2), col, 2, cv2.LINE_AA)

                        if char:
                            label = f" {char}  {int((conf or 0)*100)}% "
                            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
                            cv2.rectangle(disp, (bx1, max(0, by1 - 34)), (bx1 + tw + 4, by1), col, -1)
                            cv2.putText(disp, label, (bx1 + 2, max(24, by1 - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)

                        prog = self.hold_progress
                        if prog > 0.01:
                            cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
                            r = max(bx2 - bx1, by2 - by1) // 2 + 24
                            cv2.ellipse(disp, (cx, cy), (r, r), 0, 0, 360, (25, 35, 55), 3, cv2.LINE_AA)
                            arc_col = (34, 197, 94) if prog < 0.75 else (245, 158, 11) if prog < 0.90 else (255, 255, 255)
                            cv2.ellipse(disp, (cx, cy), (r, r), 0, -90, -90 + int(360 * prog), arc_col, 4, cv2.LINE_AA)
                else:
                    hint = "Show your hand to the camera"
                    (tw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
                    cv2.putText(disp, hint, ((w - tw) // 2, h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (65, 80, 105), 2, cv2.LINE_AA)

                elapsed_f = time.time() - self._flash_time
                if elapsed_f < C.FLASH_DUR and self._flash_char:
                    alpha = 0.80 * max(0.0, 1.0 - elapsed_f / C.FLASH_DUR)
                    fc = self._flash_char
                    (fw, fh), _ = cv2.getTextSize(fc, cv2.FONT_HERSHEY_DUPLEX, 4.5, 7)
                    fx, fy = (w - fw) // 2, (h + fh) // 2
                    overlay = disp.copy()
                    cv2.putText(overlay, fc, (fx, fy), cv2.FONT_HERSHEY_DUPLEX, 4.8, (0, 80, 120), 11, cv2.LINE_AA)
                    cv2.putText(overlay, fc, (fx, fy), cv2.FONT_HERSHEY_DUPLEX, 4.5, (0, 212, 255), 7, cv2.LINE_AA)
                    cv2.addWeighted(overlay, alpha, disp, 1.0 - alpha, 0, disp)

                if self.fq.full():
                    try:
                        self.fq.get_nowait()
                    except queue.Empty:
                        pass
                self.fq.put((disp, char, conf, top3, lat, bool(landmarks)))
            except (cv2.error, RuntimeError, ValueError) as exc:
                logger.warning("Worker frame error: %s", exc)
                continue

    def _ui_loop(self):
        if not self.running:
            return
        try:
            frame, char, conf, top3, lat, hand_present = self.fq.get_nowait()

            now = time.time()
            dt = now - self.last_time
            self.last_time = now
            if dt > 0:
                self.fps = 0.85 * self.fps + 0.15 / dt
            self.fps_lbl.configure(text=f"FPS: {int(self.fps)}")
            self.lat_lbl.configure(text=f"LAT: {int(lat)} ms")

            if hand_present:
                self.hand_badge.configure(text="✋ HAND DETECTED", text_color=C.GREEN)
                self.last_hand_time = now
                self.auto_spaced = False
            else:
                self.hand_badge.configure(text="✋ NO HAND", text_color=C.TEXT_LO)
                if (
                    self.active_tab == "translator"
                    and self.cfg.get("auto_space")
                    and self.current_word
                    and not self.auto_spaced
                    and (now - self.last_hand_time) >= float(self.cfg.get("auto_space_delay"))
                ):
                    self._space()
                    self.auto_spaced = True
                    self._toast("Auto-space inserted", C.TEXT_MID, 900)

            self.ema_conf = (0.55 * self.ema_conf + 0.45 * conf) if (conf and conf > 0) else max(0.0, self.ema_conf * 0.88)

            # Debounce + Confidence Gate
            disp_char, prog, committed_char, note = self.debouncer.update(
                char=char,
                conf=conf or 0.0,
                hand_present=hand_present,
                req_frames=int(self.cfg.get("hold_frames")),
                min_conf=float(self.cfg.get("min_confidence")),
                repeat_cooldown=float(self.cfg.get("repeat_cooldown")),
            )
            self.hold_progress = prog

            # Update Circular Gauge, Confidence Bar, Spectrum & Active Sign card
            self.update_prediction_display(disp_char, self.ema_conf, prog, note, top3=top3 or [])

            # Route committed letter based on active view
            if committed_char:
                self._flash_char = committed_char
                self._flash_time = time.time()
                self.gauge_canvas.itemconfig(self.gauge_letter, fill=C.TEXT_HI)

                if self.active_tab == "practice":
                    word = PRACTICE_WORDS[self.practice_idx % len(PRACTICE_WORDS)]
                    target = word[min(self.practice_pos, len(word) - 1)]
                    if committed_char == target:
                        self.practice_pos += 1
                        if self.practice_pos >= len(word):
                            self.practice_completed += 1
                            self._toast(f"Completed '{word}'! 🎉", C.GREEN, 1800)
                            self.practice_idx = (self.practice_idx + 1) % len(PRACTICE_WORDS)
                            self.practice_pos = 0
                            self.debouncer.reset()
                        self._refresh_practice_ui()
                else:
                    self.textbox.insert("insert", committed_char)
                    self.current_word += committed_char.lower()
                    self.total_letters += 1
                    self.letter_history.append(committed_char)
                    self._refresh_sug()
                    self._refresh_stats()
                    self._refresh_history()

            if self.active_tab == "practice":
                self.prac_hold_bar.set(prog)

            # Render camera canvas (aspect-ratio preserved)
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
            if cw > 10 and ch > 10 and self.active_tab in ("translator", "practice"):
                fh, fw = frame.shape[:2]
                scale = min(cw / fw, ch / fh)
                nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
                self._photo = ImageTk.PhotoImage(image=Image.fromarray(resized))
                if self._img_id is None:
                    self._img_id = self.canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")
                else:
                    self.canvas.itemconfig(self._img_id, image=self._photo)
                    self.canvas.coords(self._img_id, cw // 2, ch // 2)

        except queue.Empty:
            pass

        self._ui_id = self.after(14, self._ui_loop)

    def _quit(self):
        self._stop()
        cv2.destroyAllWindows()
        self.destroy()


if __name__ == "__main__":
    app = App()
    app.mainloop()
