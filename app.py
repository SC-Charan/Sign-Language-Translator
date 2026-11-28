"""
Vision Pro — High-Tier Real-Time Sign Language Translator
Engineered with 70 Biomechanical Invariants, Top-3 Probability Spectrum,
Haptic Audio Chime, and Real-Time Multi-Camera Switching.
Developed by Charan | Powered by KMEC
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

# Suppress TensorFlow & MediaPipe logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
logging.getLogger('absl').setLevel(logging.ERROR)

import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageTk
import customtkinter as ctk
from spellchecker import SpellChecker
from feature_extractor import extract_biomechanical_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class AppConfig:
    BG_MAIN = "#05070d"
    BG_SURFACE = "#0c101a"
    BG_CARD = "#121724"
    BG_CARD_BORDER = "#1c2438"
    ACCENT = "#00d4ff"
    ACCENT_HOVER = "#00b4d8"
    ACCENT_GREEN = "#10b981"
    ACCENT_AMBER = "#f59e0b"
    ACCENT_RED = "#ef4444"
    TEXT_PRIMARY = "#ffffff"
    TEXT_MUTED = "#64748b"

    MODEL_PATH = os.path.join(BASE_DIR, 'model.p')
    TASK_PATH = os.path.join(BASE_DIR, 'hand_landmarker.task')

    # Debounce parameters: 7 frames (~0.22s) for instant response
    REQUIRED_STABLE_FRAMES = 7
    BUFFER_WINDOW_SIZE = 7


class AudioFeedback:
    """Non-blocking haptic audio chime for tactile confirmation"""
    @staticmethod
    def play_commit_chime():
        def _beep():
            try:
                winsound.Beep(1400, 65)
            except Exception:
                pass
        threading.Thread(target=_beep, daemon=True).start()


class TextToSpeech:
    """Non-blocking Windows native speech synthesizer"""
    @staticmethod
    def speak(text: str):
        if not text or not text.strip():
            return
        
        def _worker():
            try:
                clean_text = text.replace('"', '').replace("'", "").strip()
                if not clean_text:
                    return
                escaped = clean_text.replace("`", "``").replace('"', '""')
                cmd = f'powershell -WindowStyle Hidden -Command "(New-Object -ComObject SAPI.SpVoice).Speak(\'{escaped}\')"'
                subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()


class SignEngine:
    """High-Tier Biomechanical 70-Feature Pose Classifier Engine"""
    def __init__(self):
        self.model = self._load_model()
        self.detector = self._init_detector()

    def _load_model(self):
        if not os.path.exists(AppConfig.MODEL_PATH):
            return None
        try:
            with open(AppConfig.MODEL_PATH, 'rb') as f:
                return pickle.load(f).get('model', None)
        except Exception:
            return None

    def _init_detector(self):
        if not os.path.exists(AppConfig.TASK_PATH):
            return None
        try:
            from mediapipe.tasks.python import vision as mp_vision
            base_options = mp.tasks.BaseOptions(model_asset_path=AppConfig.TASK_PATH)
            options = mp_vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=2,
                min_hand_detection_confidence=0.2,
                min_hand_presence_confidence=0.2
            )
            return mp_vision.HandLandmarker.create_from_options(options)
        except Exception:
            return None

    def run_inference(self, frame: np.ndarray) -> Tuple[Optional[str], float, list, Optional[list], float, Optional[Tuple[int, int, int, int]]]:
        """
        Runs 70-feature biomechanical extraction.
        Returns: (top_char, top_conf, top3_list, raw_landmarks, latency_ms, bbox)
        """
        t0 = time.perf_counter()
        if not self.detector or not self.model:
            return None, 0.0, [], None, 0.0, None

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.detector.detect(mp_img)
        inference_time_ms = (time.perf_counter() - t0) * 1000.0

        if not res.hand_landmarks:
            return None, 0.0, [], None, inference_time_ms, None

        primary_hand = res.hand_landmarks[0]
        features = extract_biomechanical_features(primary_hand, frame_w=w, frame_h=h, mirror=False)

        # Full-frame pixel bounding box
        xs = [int(l.x * w) for l in primary_hand]
        ys = [int(l.y * h) for l in primary_hand]
        bx1 = max(0, min(xs) - 20)
        by1 = max(0, min(ys) - 20)
        bx2 = min(w, max(xs) + 20)
        by2 = min(h, max(ys) + 20)
        bbox = (bx1, by1, bx2, by2)

        try:
            proba = self.model.predict_proba(features)[0]
            classes = self.model.classes_
            sorted_indices = np.argsort(proba)[::-1]

            top1_char = str(classes[sorted_indices[0]])
            top1_conf = float(proba[sorted_indices[0]])

            top3 = [
                (str(classes[sorted_indices[0]]), float(proba[sorted_indices[0]])),
                (str(classes[sorted_indices[1]]), float(proba[sorted_indices[1]])),
                (str(classes[sorted_indices[2]]), float(proba[sorted_indices[2]]))
            ]
            return top1_char, top1_conf, top3, res.hand_landmarks, inference_time_ms, bbox
        except Exception:
            return None, 0.0, [], res.hand_landmarks, inference_time_ms, bbox

    def draw_skeleton(self, frame: np.ndarray, multi_landmarks: list):
        h, w, _ = frame.shape
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),        # Index
            (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
            (9, 13), (13, 14), (14, 15), (15, 16), # Ring
            (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
            (0, 17)                                 # Base
        ]

        for hand in multi_landmarks:
            for s, e in connections:
                p1, p2 = hand[s], hand[e]
                pt1 = (int(p1.x * w), int(p1.y * h))
                pt2 = (int(p2.x * w), int(p2.y * h))
                cv2.line(frame, pt1, pt2, (255, 212, 0), 2, cv2.LINE_AA)

            for l in hand:
                cx, cy = int(l.x * w), int(l.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 212, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 2, (255, 255, 255), -1, cv2.LINE_AA)


class ModernSignUI(ctk.CTk):
    """High-Performance Real-Time Sign Language Translator Dashboard"""
    def __init__(self):
        super().__init__()
        self.title("Vision Pro — High-Tier Sign Language Translator")
        self.geometry("1440x900")
        self.minsize(1150, 780)
        self.configure(fg_color=AppConfig.BG_MAIN)

        self.engine = SignEngine()
        self.spell = SpellChecker()

        # Camera & State
        self.camera_index = 0
        self.cap: Optional[cv2.VideoCapture] = None
        self.running = False
        self.paused = False
        self.mirror_view = True
        self.show_guide = False
        self.frame_queue = queue.Queue(maxsize=1)
        self.video_thread: Optional[threading.Thread] = None

        # Recognition & Debounce
        self.pred_history = deque(maxlen=AppConfig.BUFFER_WINDOW_SIZE)
        self.current_stable_char = "-"
        self.stable_frame_count = 0
        self.has_committed = False
        self.current_word = ""

        # Performance & Canvas
        self.fps = 0.0
        self.last_frame_time = time.time()
        self.latency_ms = 0.0
        self._canvas_img_id = None
        self._current_photo = None

        self._build_sidebar()
        self._build_main_view()

        self.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.after(50, self._start_system)

    def _build_sidebar(self):
        self.sidebar = ctk.CTkFrame(
            self, width=280, corner_radius=0,
            fg_color=AppConfig.BG_SURFACE, border_width=1, border_color=AppConfig.BG_CARD_BORDER
        )
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        brand = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        brand.pack(fill="x", padx=20, pady=(35, 18))

        ctk.CTkLabel(
            brand, text="VISION PRO",
            font=ctk.CTkFont(family="Inter", size=36, weight="bold"),
            text_color=AppConfig.ACCENT
        ).pack(anchor="w")

        ctk.CTkLabel(
            brand, text="BIOMECHANICAL TRANSLATOR",
            font=ctk.CTkFont(family="Inter", size=10, weight="bold"),
            text_color=AppConfig.TEXT_MUTED
        ).pack(anchor="w", pady=(2, 0))

        # Nav Buttons
        self.btn_camera = self._nav_btn("SWITCH CAMERA 📷", self._switch_camera)
        self.btn_camera.pack(padx=16, pady=4, fill="x")

        self.btn_speak = self._nav_btn("SPEAK TEXT 🔊", self._speak_current_text)
        self.btn_speak.pack(padx=16, pady=4, fill="x")

        self.btn_clear = self._nav_btn("CLEAR BUFFER", self._reset_buffer)
        self.btn_clear.pack(padx=16, pady=4, fill="x")

        self.btn_guide = self._nav_btn("ASL GUIDE 📖", self._toggle_asl_guide)
        self.btn_guide.pack(padx=16, pady=4, fill="x")

        self.mirror_check = ctk.CTkCheckBox(
            self.sidebar, text="Mirror Video View",
            font=("Inter", 12), text_color=AppConfig.TEXT_PRIMARY,
            command=self._toggle_mirror
        )
        self.mirror_check.select()
        self.mirror_check.pack(padx=20, pady=(12, 8), anchor="w")

        # Status Badge
        self.status_card = ctk.CTkFrame(
            self.sidebar, fg_color=AppConfig.BG_CARD, corner_radius=14,
            border_width=1, border_color=AppConfig.BG_CARD_BORDER
        )
        self.status_card.pack(fill="x", padx=16, pady=12)

        ctk.CTkLabel(
            self.status_card, text="AI ENGINE STATUS",
            font=("Inter", 10, "bold"), text_color=AppConfig.TEXT_MUTED
        ).pack(anchor="w", padx=14, pady=(10, 2))

        self.status_label = ctk.CTkLabel(
            self.status_card, text="● 70-DIM BIOMECHANICAL",
            font=("Inter", 11, "bold"), text_color=AppConfig.ACCENT_GREEN
        )
        self.status_label.pack(anchor="w", padx=14, pady=(0, 10))

        # ASL Quick Signs Reference Panel
        self.asl_panel = ctk.CTkFrame(
            self.sidebar, fg_color=AppConfig.BG_CARD, corner_radius=14,
            border_width=1, border_color=AppConfig.BG_CARD_BORDER
        )
        self.asl_panel.pack(fill="both", expand=True, padx=16, pady=(0, 15))

        ctk.CTkLabel(
            self.asl_panel, text="POPULAR ASL SIGNS",
            font=("Inter", 10, "bold"), text_color=AppConfig.ACCENT
        ).pack(anchor="w", padx=14, pady=(10, 4))

        quick_text = (
            "• A: Fist, thumb straight up side\n"
            "• B: 4 fingers upright, thumb in\n"
            "• C: Cupped 'C' curve hand\n"
            "• D: Index up, others touch thumb\n"
            "• I: Pinky finger upright only\n"
            "• L: 'L' shape (index & thumb)\n"
            "• V: Peace sign (index & middle)\n"
            "• Y: 'Hang loose' (thumb & pinky)"
        )
        ctk.CTkLabel(
            self.asl_panel, text=quick_text, justify="left",
            font=("Inter", 11), text_color=AppConfig.TEXT_MUTED
        ).pack(anchor="w", padx=14, pady=(0, 10))

        # Footer
        credit_box = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        credit_box.pack(side="bottom", pady=15, fill="x", padx=20)
        ctk.CTkLabel(
            credit_box, text="DEVELOPED BY CHARAN",
            font=("Inter", 11, "bold"), text_color=AppConfig.TEXT_PRIMARY
        ).pack(anchor="w")
        ctk.CTkLabel(
            credit_box, text="POWERED BY KMEC",
            font=("Inter", 10), text_color=AppConfig.TEXT_MUTED
        ).pack(anchor="w")

    def _nav_btn(self, text: str, cmd):
        return ctk.CTkButton(
            self.sidebar, text=text, font=("Inter", 12, "bold"), height=42,
            fg_color="transparent", hover_color=AppConfig.BG_CARD, anchor="w",
            command=cmd, text_color=AppConfig.TEXT_PRIMARY, corner_radius=10
        )

    def _build_main_view(self):
        self.main_container = ctk.CTkFrame(self, fg_color="transparent")
        self.main_container.pack(side="right", fill="both", expand=True, padx=22, pady=22)

        # Left Column: Viewport & Live Stream
        self.left_panel = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.left_panel.pack(side="left", fill="both", expand=True, padx=(0, 18))

        self.cam_card = ctk.CTkFrame(
            self.left_panel, fg_color="#000000", corner_radius=18,
            border_width=1, border_color=AppConfig.BG_CARD_BORDER
        )
        self.cam_card.pack(fill="both", expand=True)

        self.video_canvas = tk.Canvas(
            self.cam_card, bg="#000000", highlightthickness=0, bd=0
        )
        self.video_canvas.pack(fill="both", expand=True, padx=4, pady=4)

        # Metrics Bar
        self.metrics_bar = ctk.CTkFrame(self.left_panel, fg_color="transparent", height=36)
        self.metrics_bar.pack(fill="x", pady=(10, 0))

        self.fps_lbl = ctk.CTkLabel(
            self.metrics_bar, text="FPS: --", font=("Inter", 12, "bold"), text_color=AppConfig.TEXT_MUTED
        )
        self.fps_lbl.pack(side="left", padx=8)

        self.latency_lbl = ctk.CTkLabel(
            self.metrics_bar, text="LATENCY: -- ms", font=("Inter", 12, "bold"), text_color=AppConfig.TEXT_MUTED
        )
        self.latency_lbl.pack(side="left", padx=8)

        self.cam_lbl = ctk.CTkLabel(
            self.metrics_bar, text=f"CAM: {self.camera_index}", font=("Inter", 12, "bold"), text_color=AppConfig.ACCENT
        )
        self.cam_lbl.pack(side="left", padx=8)

        self.pause_btn = ctk.CTkButton(
            self.metrics_bar, text="PAUSE FEED", width=105, height=30, corner_radius=15,
            fg_color=AppConfig.BG_CARD, hover_color=AppConfig.BG_CARD_BORDER,
            font=("Inter", 11, "bold"), text_color=AppConfig.TEXT_PRIMARY, command=self._toggle_pause
        )
        self.pause_btn.pack(side="right", padx=8)

        # Right Column: Detection, Probability Spectrum, and Output Buffer
        self.right_panel = ctk.CTkFrame(self.main_container, fg_color="transparent", width=460)
        self.right_panel.pack(side="right", fill="both")
        self.right_panel.pack_propagate(False)

        # Card 1: Active Gesture & Top-3 Spectrum
        self.pred_card = ctk.CTkFrame(
            self.right_panel, fg_color=AppConfig.BG_CARD, corner_radius=18,
            border_width=1, border_color=AppConfig.BG_CARD_BORDER
        )
        self.pred_card.pack(fill="x", pady=(0, 14))

        top_pred_strip = ctk.CTkFrame(self.pred_card, fg_color="transparent")
        top_pred_strip.pack(fill="x", padx=20, pady=(16, 0))

        ctk.CTkLabel(
            top_pred_strip, text="ACTIVE GESTURE", font=("Inter", 11, "bold"), text_color=AppConfig.ACCENT
        ).pack(side="left")

        self.conf_badge = ctk.CTkLabel(
            top_pred_strip, text="0%", font=("Inter", 11, "bold"), text_color=AppConfig.TEXT_MUTED
        )
        self.conf_badge.pack(side="right")

        self.char_lbl = ctk.CTkLabel(
            self.pred_card, text="-", font=("Inter", 100, "bold"), text_color=AppConfig.TEXT_PRIMARY
        )
        self.char_lbl.pack(pady=(0, 2))

        self.prog_bar = ctk.CTkProgressBar(
            self.pred_card, height=8, fg_color="#0a0f1d", progress_color=AppConfig.ACCENT
        )
        self.prog_bar.set(0)
        self.prog_bar.pack(fill="x", padx=35, pady=(0, 14))

        # Top-3 Live Probability Spectrum
        spec_frame = ctk.CTkFrame(self.pred_card, fg_color="transparent")
        spec_frame.pack(fill="x", padx=20, pady=(0, 16))

        self.spec_bars = []
        for rank in range(3):
            row = ctk.CTkFrame(spec_frame, fg_color="transparent")
            row.pack(fill="x", pady=2)

            lbl = ctk.CTkLabel(row, text=f"#{rank+1} --", width=55, anchor="w", font=("Inter", 10, "bold"), text_color=AppConfig.TEXT_MUTED)
            lbl.pack(side="left")

            bar = ctk.CTkProgressBar(row, height=6, fg_color="#080c14", progress_color=AppConfig.ACCENT if rank==0 else "#334155")
            bar.set(0)
            bar.pack(side="left", fill="x", expand=True, padx=8)

            pct = ctk.CTkLabel(row, text="0%", width=40, anchor="e", font=("Inter", 10), text_color=AppConfig.TEXT_MUTED)
            pct.pack(side="right")

            self.spec_bars.append((lbl, bar, pct))

        # Card 2: Translation Output & Suggestions
        self.buff_card = ctk.CTkFrame(
            self.right_panel, fg_color=AppConfig.BG_CARD, corner_radius=18,
            border_width=1, border_color=AppConfig.BG_CARD_BORDER
        )
        self.buff_card.pack(fill="both", expand=True)

        sug_header = ctk.CTkFrame(self.buff_card, fg_color="transparent")
        sug_header.pack(fill="x", padx=20, pady=(14, 4))

        ctk.CTkLabel(
            sug_header, text="PREDICTIVE SUGGESTIONS", font=("Inter", 10, "bold"), text_color=AppConfig.TEXT_MUTED
        ).pack(side="left")

        self.sug_strip = ctk.CTkFrame(self.buff_card, fg_color="transparent", height=36)
        self.sug_strip.pack(fill="x", padx=16, pady=(0, 8))

        self.buff_text = ctk.CTkTextbox(
            self.buff_card, font=("Inter", 22, "bold"), fg_color="#070a12",
            text_color=AppConfig.ACCENT, corner_radius=14, border_width=1,
            border_color=AppConfig.BG_CARD_BORDER, wrap="word"
        )
        self.buff_text.pack(fill="both", expand=True, padx=16, pady=(0, 12))

        # Action Buttons
        btn_strip = ctk.CTkFrame(self.buff_card, fg_color="transparent")
        btn_strip.pack(fill="x", padx=16, pady=(0, 14))

        ctk.CTkButton(
            btn_strip, text="SPACE ␣", width=82, height=36, corner_radius=10,
            fg_color="#1e293b", hover_color="#334155", font=("Inter", 11, "bold"),
            command=self._insert_space
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            btn_strip, text="DELETE ⌫", width=82, height=36, corner_radius=10,
            fg_color="#1e293b", hover_color="#334155", font=("Inter", 11, "bold"),
            command=self._backspace
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            btn_strip, text="SPEAK 🔊", width=82, height=36, corner_radius=10,
            fg_color=AppConfig.ACCENT, hover_color=AppConfig.ACCENT_HOVER,
            text_color="#000000", font=("Inter", 11, "bold"),
            command=self._speak_current_text
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            btn_strip, text="CLEAR", width=68, height=36, corner_radius=10,
            fg_color="#ef4444", hover_color="#dc2626", font=("Inter", 11, "bold"),
            command=self._reset_buffer
        ).pack(side="right", padx=3)

    def _toggle_mirror(self):
        self.mirror_view = self.mirror_check.get() == 1

    def _toggle_asl_guide(self):
        self.show_guide = not self.show_guide
        if self.show_guide:
            self.asl_panel.pack(fill="both", expand=True, padx=16, pady=(0, 15))
        else:
            self.asl_panel.pack_forget()

    def _switch_camera(self):
        self.camera_index = 1 if self.camera_index == 0 else 0
        self.cam_lbl.configure(text=f"CAM: {self.camera_index}")
        self._stop_system()
        self.after(300, self._start_system)

    def _update_suggestions(self):
        for widget in self.sug_strip.winfo_children():
            widget.destroy()

        if not self.current_word:
            return

        prefix = self.current_word.lower()
        matches = [w for w in self.spell.word_frequency.keys() if w.startswith(prefix)]
        matches = sorted(matches, key=lambda w: self.spell.word_frequency[w], reverse=True)[:4]

        if not matches:
            candidates = self.spell.candidates(prefix)
            matches = list(candidates)[:4] if candidates else []

        for word in matches:
            ctk.CTkButton(
                self.sug_strip, text=str(word).upper(), width=85, height=30,
                corner_radius=14, fg_color="#1b2333", hover_color=AppConfig.ACCENT,
                text_color=AppConfig.TEXT_PRIMARY, font=("Inter", 10, "bold"),
                command=lambda w=word: self._apply_suggestion(w)
            ).pack(side="left", padx=3)

    def _apply_suggestion(self, word: str):
        start_idx = f"end-{len(self.current_word) + 1}c"
        self.buff_text.delete(start_idx, "end-1c")
        self.buff_text.insert("insert", word.upper() + " ")
        self.current_word = ""
        self._update_suggestions()

    def _insert_space(self):
        self.buff_text.insert("insert", " ")
        self.current_word = ""
        self._update_suggestions()

    def _backspace(self):
        content = self.buff_text.get("1.0", "end-1c")
        if content:
            self.buff_text.delete("end-2c", "end-1c")
        if self.current_word:
            self.current_word = self.current_word[:-1]
        self._update_suggestions()

    def _speak_current_text(self):
        text = self.buff_text.get("1.0", "end-1c").strip()
        if text:
            TextToSpeech.speak(text)

    def _toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.configure(text="RESUME FEED" if self.paused else "PAUSE FEED")

    def _start_system(self):
        if self.running:
            return

        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap.isOpened():
            self.status_label.configure(text="● CAMERA ERROR", text_color=AppConfig.ACCENT_RED)
            return

        for _ in range(3):
            self.cap.read()

        self.running = True
        self.paused = False
        self.status_label.configure(text="● 70-DIM BIOMECHANICAL", text_color=AppConfig.ACCENT_GREEN)

        self.video_thread = threading.Thread(target=self._video_worker, daemon=True)
        self.video_thread.start()
        self._ui_update_loop()

    def _stop_system(self):
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.status_label.configure(text="● STANDBY", text_color=AppConfig.TEXT_MUTED)

    def _video_worker(self):
        while self.running:
            if self.paused:
                time.sleep(0.04)
                continue

            try:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue

                char, conf, top3, multi_landmarks, lat_ms, bbox = self.engine.run_inference(frame)

                display_frame = cv2.flip(frame, 1) if self.mirror_view else frame
                h, w = frame.shape[:2]

                # Draw skeleton and HUD
                if multi_landmarks:
                    if self.mirror_view:
                        # Invert skeleton coordinates for mirrored view
                        flipped_landmarks = []
                        for hand in multi_landmarks:
                            flipped_hand = []
                            for l in hand:
                                class MockL:
                                    def __init__(self, x, y): self.x, self.y = x, y
                                flipped_hand.append(MockL(1.0 - l.x, l.y))
                            flipped_landmarks.append(flipped_hand)
                        self.engine.draw_skeleton(display_frame, flipped_landmarks)
                    else:
                        self.engine.draw_skeleton(display_frame, multi_landmarks)

                    if bbox:
                        bx1, by1, bx2, by2 = bbox
                        if self.mirror_view:
                            nbx1 = w - bx2
                            nbx2 = w - bx1
                            bx1, bx2 = nbx1, nbx2

                        cv2.rectangle(display_frame, (bx1, by1), (bx2, by2), (0, 212, 255), 2)
                        if char:
                            tag = f"{char} ({int(conf * 100)}%)"
                            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
                            cv2.rectangle(display_frame, (bx1, max(0, by1 - 32)), (bx1 + tw + 12, by1), (0, 212, 255), -1)
                            cv2.putText(display_frame, tag, (bx1 + 6, max(22, by1 - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)

                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass

                self.frame_queue.put((display_frame, char, conf, top3, lat_ms))
            except Exception:
                continue

    def _ui_update_loop(self):
        if not self.running:
            return

        try:
            frame, char, conf, top3, lat_ms = self.frame_queue.get_nowait()

            now = time.time()
            dt = now - self.last_frame_time
            self.last_frame_time = now
            if dt > 0:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)

            self.fps_lbl.configure(text=f"FPS: {int(self.fps)}")
            self.latency_lbl.configure(text=f"LATENCY: {int(lat_ms)} ms")

            # Update Top-3 Spectrum Bars
            if top3 and len(top3) == 3:
                for idx in range(3):
                    c, p = top3[idx]
                    lbl, bar, pct = self.spec_bars[idx]
                    lbl.configure(text=f"#{idx+1} {c}", text_color=AppConfig.ACCENT if idx==0 else AppConfig.TEXT_MUTED)
                    bar.set(p)
                    pct.configure(text=f"{int(p*100)}%")
            else:
                for idx in range(3):
                    lbl, bar, pct = self.spec_bars[idx]
                    lbl.configure(text=f"#{idx+1} --", text_color=AppConfig.TEXT_MUTED)
                    bar.set(0)
                    pct.configure(text="0%")

            # Rolling Consensus Debouncer
            if char:
                self.pred_history.append(char)
                self.conf_badge.configure(text=f"{int(conf * 100)}%")
            else:
                self.pred_history.append(None)
                self.conf_badge.configure(text="--")

            counts = Counter([c for c in self.pred_history if c is not None])
            if counts:
                dominant_char, dominant_count = counts.most_common(1)[0]
                if dominant_count >= 3:
                    self.current_stable_char = dominant_char
                    self.char_lbl.configure(text=dominant_char)

                    if not self.has_committed:
                        self.stable_frame_count += 1
                        progress = min(self.stable_frame_count / AppConfig.REQUIRED_STABLE_FRAMES, 1.0)
                        self.prog_bar.set(progress)

                        if self.stable_frame_count >= AppConfig.REQUIRED_STABLE_FRAMES:
                            self.current_word += dominant_char.lower()
                            self.buff_text.insert("insert", dominant_char)
                            self.has_committed = True
                            AudioFeedback.play_commit_chime()
                            self._update_suggestions()
                else:
                    self.stable_frame_count = max(0, self.stable_frame_count - 1)
                    self.prog_bar.set(self.stable_frame_count / AppConfig.REQUIRED_STABLE_FRAMES)
            else:
                self.current_stable_char = "-"
                self.char_lbl.configure(text="-")
                self.stable_frame_count = 0
                self.has_committed = False
                self.prog_bar.set(0)

            # High-Speed Hardware Canvas Render
            cw = self.video_canvas.winfo_width()
            ch = self.video_canvas.winfo_height()

            if cw > 10 and ch > 10:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (cw, ch), interpolation=cv2.INTER_NEAREST)
                pil_img = Image.fromarray(resized)
                self._current_photo = ImageTk.PhotoImage(image=pil_img)

                if self._canvas_img_id is None:
                    self._canvas_img_id = self.video_canvas.create_image(
                        cw // 2, ch // 2, image=self._current_photo, anchor="center"
                    )
                else:
                    self.video_canvas.itemconfig(self._canvas_img_id, image=self._current_photo)
                    self.video_canvas.coords(self._canvas_img_id, cw // 2, ch // 2)

        except queue.Empty:
            pass

        self.after(16, self._ui_update_loop)

    def _reset_buffer(self):
        self.current_word = ""
        self.buff_text.delete("1.0", "end")
        self._update_suggestions()

    def on_closing(self):
        self.running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        self.destroy()


if __name__ == "__main__":
    app = ModernSignUI()
    app.mainloop()
