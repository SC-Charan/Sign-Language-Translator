"""
Vision Pro - Sign Language Translator
Real-time American Sign Language (ASL) Alphabet Recognition & Text/Speech Translation Engine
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
from typing import Optional, Tuple, List

# Suppress Mediapipe & TensorFlow verbose logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
logging.getLogger('absl').setLevel(logging.ERROR)

import cv2
import numpy as np
import mediapipe as mp
from PIL import Image
import customtkinter as ctk
from spellchecker import SpellChecker

# Determine project directory for reliable asset loading
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Configure CustomTkinter Theme
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class AppConfig:
    """Application Styling and Detection Parameters"""
    # Luminous Glassmorphic Palette
    BG_MAIN = "#06080e"
    BG_SURFACE = "#0d111a"
    BG_CARD = "#131926"
    BG_CARD_BORDER = "#1f293d"
    ACCENT = "#00d4ff"
    ACCENT_HOVER = "#00b4d8"
    ACCENT_GREEN = "#10b981"
    ACCENT_AMBER = "#f59e0b"
    ACCENT_RED = "#ef4444"
    TEXT_PRIMARY = "#ffffff"
    TEXT_MUTED = "#64748b"

    # Asset Paths
    MODEL_PATH = os.path.join(BASE_DIR, 'model.p')
    TASK_PATH = os.path.join(BASE_DIR, 'hand_landmarker.task')

    # Recognition Parameters
    CONFIDENCE_LIMIT = 0.70
    HOLD_TIME = 0.65  # Seconds of steady pose before character commit
    MAX_FEATURES = 84


class TextToSpeech:
    """Lightweight Native Text-to-Speech Engine"""
    @staticmethod
    def speak(text: str):
        if not text or not text.strip():
            return
        
        def _speak_worker():
            try:
                clean_text = text.replace('"', '').replace("'", "").strip()
                if not clean_text:
                    return
                # Windows native SAPI speech synthesis
                if sys.platform.startswith('win'):
                    escaped = clean_text.replace("`", "``").replace('"', '""')
                    cmd = f'powershell -WindowStyle Hidden -Command "(New-Object -ComObject SAPI.SpVoice).Speak(\'{escaped}\')"'
                    subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass

        threading.Thread(target=_speak_worker, daemon=True).start()


class SignEngine:
    """MediaPipe Landmark Extraction and Random Forest Classifier Engine"""
    def __init__(self):
        self.model = self._load_model()
        self.detector = self._init_detector()

    def _load_model(self):
        if not os.path.exists(AppConfig.MODEL_PATH):
            return None
        try:
            with open(AppConfig.MODEL_PATH, 'rb') as f:
                data = pickle.load(f)
                return data.get('model', None)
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

    def run_inference(self, frame: np.ndarray) -> Tuple[Optional[str], float, Optional[list], float]:
        """Runs landmarker detection and prediction on the frame."""
        t0 = time.perf_counter()
        if not self.detector or not self.model:
            return None, 0.0, None, 0.0

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.detector.detect(mp_img)

        inference_time_ms = (time.perf_counter() - t0) * 1000.0

        if not res.hand_landmarks:
            return None, 0.0, None, inference_time_ms

        # Normalize primary hand coordinates relative to top-left bounding landmark
        primary_hand = res.hand_landmarks[0]
        x_coords = [l.x for l in primary_hand]
        y_coords = [l.y for l in primary_hand]
        min_x, min_y = min(x_coords), min(y_coords)

        data = []
        for l in primary_hand:
            data.extend([l.x - min_x, l.y - min_y])

        # Pad vector to match model input dimension (84)
        vec = np.array(data, dtype=np.float32).reshape(1, -1)
        if vec.shape[1] < AppConfig.MAX_FEATURES:
            vec = np.pad(vec, ((0, 0), (0, AppConfig.MAX_FEATURES - vec.shape[1])), 'constant')
        else:
            vec = vec[:, :AppConfig.MAX_FEATURES]

        try:
            proba = self.model.predict_proba(vec)[0]
            pred = self.model.predict(vec)[0]
            confidence = float(np.max(proba))
            return str(pred), confidence, res.hand_landmarks, inference_time_ms
        except Exception:
            return None, 0.0, res.hand_landmarks, inference_time_ms

    def draw_skeleton(self, frame: np.ndarray, multi_landmarks: list):
        """Draws aesthetic luminous hand skeleton overlays on the frame."""
        h, w, _ = frame.shape
        connections = [
            # Thumb
            (0, 1), (1, 2), (2, 3), (3, 4),
            # Index
            (0, 5), (5, 6), (6, 7), (7, 8),
            # Middle
            (5, 9), (9, 10), (10, 11), (11, 12),
            # Ring
            (9, 13), (13, 14), (14, 15), (15, 16),
            # Pinky
            (13, 17), (17, 18), (18, 19), (19, 20),
            # Palm base
            (0, 17)
        ]

        for hand in multi_landmarks:
            # Bones
            for start_idx, end_idx in connections:
                p1, p2 = hand[start_idx], hand[end_idx]
                pt1 = (int(p1.x * w), int(p1.y * h))
                pt2 = (int(p2.x * w), int(p2.y * h))
                cv2.line(frame, pt1, pt2, (255, 212, 0), 2, cv2.LINE_AA)

            # Joints
            for l in hand:
                cx, cy = int(l.x * w), int(l.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 212, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 2, (255, 255, 255), -1, cv2.LINE_AA)


class ModernSignUI(ctk.CTk):
    """Next-Gen Sign Language Translator Dashboard"""
    def __init__(self):
        super().__init__()
        self.title("Vision Pro — Sign Language Translator")
        self.geometry("1440x920")
        self.minsize(1200, 800)
        self.configure(fg_color=AppConfig.BG_MAIN)

        self.engine = SignEngine()
        self.spell = SpellChecker()

        # Threading & Capture State
        self.cap: Optional[cv2.VideoCapture] = None
        self.running = False
        self.paused = False
        self.frame_queue = queue.Queue(maxsize=1)
        self.video_worker_thread: Optional[threading.Thread] = None

        # Recognition State
        self.current_word = ""
        self.current_char = "-"
        self.confidence = 0.0
        self.hold_start = 0.0
        self.last_char = ""
        self.added_flag = False
        self.fps = 0.0
        self.last_frame_time = time.time()
        self.latency_ms = 0.0

        # UI References
        self.video_ctk_image = None

        # Build Layout
        self._build_sidebar()
        self._build_main_view()
        self._show_welcome()

        # Graceful Window Close Handler
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def _build_sidebar(self):
        self.sidebar = ctk.CTkFrame(
            self, width=280, corner_radius=0,
            fg_color=AppConfig.BG_SURFACE, border_width=1, border_color=AppConfig.BG_CARD_BORDER
        )
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        # Brand Header
        brand_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        brand_frame.pack(fill="x", padx=25, pady=(40, 30))
        
        logo = ctk.CTkLabel(
            brand_frame, text="VISION", 
            font=ctk.CTkFont(family="Inter", size=42, weight="bold"), 
            text_color=AppConfig.ACCENT
        )
        logo.pack(anchor="w")

        tagline = ctk.CTkLabel(
            brand_frame, text="SIGN LANGUAGE TRANSLATOR", 
            font=ctk.CTkFont(family="Inter", size=11, weight="bold"), 
            text_color=AppConfig.TEXT_MUTED
        )
        tagline.pack(anchor="w", pady=(2, 0))

        # Nav Buttons
        self.btn_dashboard = self._nav_btn("DASHBOARD", self._show_dashboard)
        self.btn_dashboard.pack(padx=20, pady=6, fill="x")

        self.btn_toggle = self._nav_btn("START SYSTEM", self._toggle_system)
        self.btn_toggle.pack(padx=20, pady=6, fill="x")

        self.btn_speak = self._nav_btn("SPEAK TEXT", self._speak_current_text)
        self.btn_speak.pack(padx=20, pady=6, fill="x")

        self.btn_clear = self._nav_btn("CLEAR ALL", self._reset_buffer)
        self.btn_clear.pack(padx=20, pady=6, fill="x")

        # System Status Indicator
        self.status_card = ctk.CTkFrame(
            self.sidebar, fg_color=AppConfig.BG_CARD, corner_radius=16,
            border_width=1, border_color=AppConfig.BG_CARD_BORDER
        )
        self.status_card.pack(fill="x", padx=20, pady=25)
        
        ctk.CTkLabel(
            self.status_card, text="SYSTEM STATUS", 
            font=("Inter", 10, "bold"), text_color=AppConfig.TEXT_MUTED
        ).pack(anchor="w", padx=16, pady=(12, 2))

        self.status_label = ctk.CTkLabel(
            self.status_card, text="● READY", 
            font=("Inter", 12, "bold"), text_color=AppConfig.ACCENT_GREEN
        )
        self.status_label.pack(anchor="w", padx=16, pady=(0, 12))

        # Footer Credits
        credit_box = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        credit_box.pack(side="bottom", pady=25, fill="x", padx=25)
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
            self.sidebar, text=text, font=("Inter", 13, "bold"), height=50,
            fg_color="transparent", hover_color=AppConfig.BG_CARD, anchor="w",
            command=cmd, text_color=AppConfig.TEXT_PRIMARY, corner_radius=12
        )

    def _build_main_view(self):
        self.main_container = ctk.CTkFrame(self, fg_color="transparent")
        self.main_container.pack(side="right", fill="both", expand=True, padx=30, pady=30)
        self.grid = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.grid.pack(fill="both", expand=True)

    def _show_welcome(self):
        for widget in self.grid.winfo_children():
            widget.destroy()

        welcome_panel = ctk.CTkFrame(
            self.grid, fg_color=AppConfig.BG_CARD, corner_radius=24,
            border_width=1, border_color=AppConfig.BG_CARD_BORDER
        )
        welcome_panel.pack(fill="both", expand=True)

        content = ctk.CTkFrame(welcome_panel, fg_color="transparent")
        content.place(relx=0.5, rely=0.5, anchor="center")

        ctk.CTkLabel(
            content, text="Vision Sign Language Translator",
            font=("Inter", 44, "bold"), text_color=AppConfig.TEXT_PRIMARY
        ).pack(pady=(0, 12))

        ctk.CTkLabel(
            content,
            text="Real-time ASL hand gesture recognition with instant text translation & speech synthesis.",
            font=("Inter", 15), text_color=AppConfig.TEXT_MUTED
        ).pack(pady=(0, 36))

        ctk.CTkButton(
            content, text="LAUNCH TRANSLATOR", height=60, width=280,
            corner_radius=30, fg_color=AppConfig.ACCENT, hover_color=AppConfig.ACCENT_HOVER,
            font=("Inter", 16, "bold"), text_color="#000000", command=self._start_system
        ).pack()

    def _show_dashboard(self):
        for widget in self.grid.winfo_children():
            widget.destroy()

        # Left Column: Video Viewport & Camera Metrics
        self.left_panel = ctk.CTkFrame(self.grid, fg_color="transparent")
        self.left_panel.pack(side="left", fill="both", expand=True, padx=(0, 20))

        # Viewport Card
        self.cam_card = ctk.CTkFrame(
            self.left_panel, fg_color="#000000", corner_radius=20,
            border_width=1, border_color=AppConfig.BG_CARD_BORDER
        )
        self.cam_card.pack(fill="both", expand=True)

        self.video_lbl = ctk.CTkLabel(self.cam_card, text="", corner_radius=18)
        self.video_lbl.pack(fill="both", expand=True, padx=4, pady=4)

        # Metrics Bar beneath Viewport
        self.metrics_bar = ctk.CTkFrame(self.left_panel, fg_color="transparent", height=42)
        self.metrics_bar.pack(fill="x", pady=(12, 0))

        self.fps_lbl = ctk.CTkLabel(
            self.metrics_bar, text="FPS: --", font=("Inter", 12, "bold"), text_color=AppConfig.TEXT_MUTED
        )
        self.fps_lbl.pack(side="left", padx=10)

        self.latency_lbl = ctk.CTkLabel(
            self.metrics_bar, text="LATENCY: -- ms", font=("Inter", 12, "bold"), text_color=AppConfig.TEXT_MUTED
        )
        self.latency_lbl.pack(side="left", padx=10)

        # Pause/Resume Button
        self.pause_btn = ctk.CTkButton(
            self.metrics_bar, text="PAUSE FEED", width=120, height=32, corner_radius=16,
            fg_color=AppConfig.BG_CARD, hover_color=AppConfig.BG_CARD_BORDER,
            font=("Inter", 11, "bold"), text_color=AppConfig.TEXT_PRIMARY, command=self._toggle_pause
        )
        self.pause_btn.pack(side="right", padx=10)

        # Right Column: Detection, Suggestions, and Output Buffer
        self.right_panel = ctk.CTkFrame(self.grid, fg_color="transparent", width=460)
        self.right_panel.pack(side="right", fill="both")
        self.right_panel.pack_propagate(False)

        # Card 1: Detected Sign
        self.pred_card = ctk.CTkFrame(
            self.right_panel, fg_color=AppConfig.BG_CARD, corner_radius=20,
            border_width=1, border_color=AppConfig.BG_CARD_BORDER
        )
        self.pred_card.pack(fill="x", pady=(0, 16))

        top_pred_strip = ctk.CTkFrame(self.pred_card, fg_color="transparent")
        top_pred_strip.pack(fill="x", padx=25, pady=(20, 0))

        ctk.CTkLabel(
            top_pred_strip, text="CURRENT SIGN", font=("Inter", 11, "bold"), text_color=AppConfig.ACCENT
        ).pack(side="left")

        self.conf_badge = ctk.CTkLabel(
            top_pred_strip, text="0%", font=("Inter", 11, "bold"), text_color=AppConfig.TEXT_MUTED
        )
        self.conf_badge.pack(side="right")

        self.char_lbl = ctk.CTkLabel(
            self.pred_card, text="-", font=("Inter", 130, "bold"), text_color=AppConfig.TEXT_PRIMARY
        )
        self.char_lbl.pack(pady=(0, 10))

        self.prog_bar = ctk.CTkProgressBar(
            self.pred_card, height=10, fg_color="#0a0f1d", progress_color=AppConfig.ACCENT
        )
        self.prog_bar.set(0)
        self.prog_bar.pack(fill="x", padx=40, pady=(0, 24))

        # Card 2: Translation Buffer & Interactive Keyboard Strip
        self.buff_card = ctk.CTkFrame(
            self.right_panel, fg_color=AppConfig.BG_CARD, corner_radius=20,
            border_width=1, border_color=AppConfig.BG_CARD_BORDER
        )
        self.buff_card.pack(fill="both", expand=True)

        # Suggestion Strip
        sug_header = ctk.CTkFrame(self.buff_card, fg_color="transparent")
        sug_header.pack(fill="x", padx=24, pady=(20, 6))

        ctk.CTkLabel(
            sug_header, text="PREDICTIVE SUGGESTIONS", font=("Inter", 10, "bold"), text_color=AppConfig.TEXT_MUTED
        ).pack(side="left")

        self.sug_strip = ctk.CTkFrame(self.buff_card, fg_color="transparent", height=42)
        self.sug_strip.pack(fill="x", padx=20, pady=(0, 10))

        # Text Output Display
        self.buff_text = ctk.CTkTextbox(
            self.buff_card, font=("Inter", 24, "bold"), fg_color="#080b13",
            text_color=AppConfig.ACCENT, corner_radius=16, border_width=1,
            border_color=AppConfig.BG_CARD_BORDER, wrap="word"
        )
        self.buff_text.pack(fill="both", expand=True, padx=20, pady=(0, 16))

        # Action Button Strip: Space, Backspace, Speak, Clear
        btn_strip = ctk.CTkFrame(self.buff_card, fg_color="transparent")
        btn_strip.pack(fill="x", padx=20, pady=(0, 20))

        ctk.CTkButton(
            btn_strip, text="SPACE ␣", width=88, height=38, corner_radius=12,
            fg_color="#1e293b", hover_color="#334155", font=("Inter", 11, "bold"),
            command=self._insert_space
        ).pack(side="left", padx=4)

        ctk.CTkButton(
            btn_strip, text="DELETE ⌫", width=88, height=38, corner_radius=12,
            fg_color="#1e293b", hover_color="#334155", font=("Inter", 11, "bold"),
            command=self._backspace
        ).pack(side="left", padx=4)

        ctk.CTkButton(
            btn_strip, text="SPEAK 🔊", width=88, height=38, corner_radius=12,
            fg_color=AppConfig.ACCENT, hover_color=AppConfig.ACCENT_HOVER,
            text_color="#000000", font=("Inter", 11, "bold"),
            command=self._speak_current_text
        ).pack(side="left", padx=4)

        ctk.CTkButton(
            btn_strip, text="CLEAR", width=70, height=38, corner_radius=12,
            fg_color="#ef4444", hover_color="#dc2626", font=("Inter", 11, "bold"),
            command=self._reset_buffer
        ).pack(side="right", padx=4)

    def _update_suggestions(self):
        if not hasattr(self, 'sug_strip'):
            return

        for widget in self.sug_strip.winfo_children():
            widget.destroy()

        if not self.current_word:
            return

        prefix = self.current_word.lower()

        # 1. High-frequency prefix autocompletion
        matches = [w for w in self.spell.word_frequency.keys() if w.startswith(prefix)]
        matches = sorted(matches, key=lambda w: self.spell.word_frequency[w], reverse=True)[:4]

        # 2. Fallback to spelling candidate distance
        if not matches:
            candidates = self.spell.candidates(prefix)
            matches = list(candidates)[:4] if candidates else []

        for word in matches:
            ctk.CTkButton(
                self.sug_strip, text=str(word).upper(), width=90, height=32,
                corner_radius=16, fg_color="#1b2333", hover_color=AppConfig.ACCENT,
                text_color=AppConfig.TEXT_PRIMARY, font=("Inter", 11, "bold"),
                command=lambda w=word: self._apply_suggestion(w)
            ).pack(side="left", padx=4)

    def _apply_suggestion(self, word: str):
        if not hasattr(self, 'buff_text'):
            return
        # Replace the active word prefix with the chosen suggestion + space
        start_idx = f"end-{len(self.current_word) + 1}c"
        self.buff_text.delete(start_idx, "end-1c")
        self.buff_text.insert("insert", word.upper() + " ")
        self.current_word = ""
        self._update_suggestions()

    def _insert_space(self):
        if hasattr(self, 'buff_text'):
            self.buff_text.insert("insert", " ")
        self.current_word = ""
        self._update_suggestions()

    def _backspace(self):
        if hasattr(self, 'buff_text'):
            content = self.buff_text.get("1.0", "end-1c")
            if content:
                self.buff_text.delete("end-2c", "end-1c")
        if self.current_word:
            self.current_word = self.current_word[:-1]
        self._update_suggestions()

    def _speak_current_text(self):
        if hasattr(self, 'buff_text'):
            text = self.buff_text.get("1.0", "end-1c").strip()
            if text:
                TextToSpeech.speak(text)

    def _toggle_system(self):
        if not self.running:
            self._start_system()
        else:
            self._stop_system()

    def _toggle_pause(self):
        self.paused = not self.paused
        if hasattr(self, 'pause_btn'):
            self.pause_btn.configure(text="RESUME FEED" if self.paused else "PAUSE FEED")

    def _start_system(self):
        if self.running:
            return

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.status_label.configure(text="● CAMERA ERROR", text_color=AppConfig.ACCENT_RED)
            return

        self.running = True
        self.paused = False
        self.btn_toggle.configure(text="STOP SYSTEM")
        self.status_label.configure(text="● TRANSLATING", text_color=AppConfig.ACCENT_GREEN)

        self._show_dashboard()

        self.video_worker_thread = threading.Thread(target=self._video_worker, daemon=True)
        self.video_worker_thread.start()
        self._ui_update_loop()

    def _stop_system(self):
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None

        self.btn_toggle.configure(text="START SYSTEM")
        self.status_label.configure(text="● STANDBY", text_color=AppConfig.TEXT_MUTED)

    def _video_worker(self):
        while self.running:
            if self.paused:
                time.sleep(0.05)
                continue

            try:
                ret, frame = self.cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                # Mirror frame for intuitive real-time interaction
                frame = cv2.flip(frame, 1)

                char, conf, multi_landmarks, lat_ms = self.engine.run_inference(frame)
                if multi_landmarks:
                    self.engine.draw_skeleton(frame, multi_landmarks)

                # Queue the latest processed frame
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass

                self.frame_queue.put((frame, char, conf, lat_ms))
            except Exception:
                continue

    def _ui_update_loop(self):
        if not self.running:
            return

        try:
            frame, char, conf, lat_ms = self.frame_queue.get_nowait()

            # Calculate FPS
            now = time.time()
            dt = now - self.last_frame_time
            self.last_frame_time = now
            if dt > 0:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)

            if hasattr(self, 'fps_lbl'):
                self.fps_lbl.configure(text=f"FPS: {int(self.fps)}")
            if hasattr(self, 'latency_lbl'):
                self.latency_lbl.configure(text=f"LATENCY: {int(lat_ms)} ms")

            # Gesture Hold-to-Commit Logic
            if char and conf >= AppConfig.CONFIDENCE_LIMIT:
                self.current_char = char
                self.confidence = conf

                if hasattr(self, 'conf_badge'):
                    self.conf_badge.configure(text=f"{int(conf * 100)}%")

                if char == self.last_char:
                    dur = time.time() - self.hold_start
                    progress = min(dur / AppConfig.HOLD_TIME, 1.0)
                    self.prog_bar.set(progress)

                    if dur >= AppConfig.HOLD_TIME and not self.added_flag:
                        self.current_word += char.lower()
                        if hasattr(self, 'buff_text'):
                            self.buff_text.insert("insert", char)
                        self.added_flag = True
                        self._update_suggestions()
                else:
                    self.last_char = char
                    self.hold_start = time.time()
                    self.added_flag = False
                    self.prog_bar.set(0)
            else:
                self.current_char = "-"
                self.prog_bar.set(0)
                if hasattr(self, 'conf_badge'):
                    self.conf_badge.configure(text="--")

            if hasattr(self, 'char_lbl'):
                self.char_lbl.configure(text=self.current_char)

            # High-DPI Compliant CTkImage Rendering (Eliminates Warning Spam)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            target_w = max(self.cam_card.winfo_width() - 8, 480)
            target_h = max(self.cam_card.winfo_height() - 8, 320)
            pil_img = Image.fromarray(cv2.resize(rgb_frame, (target_w, target_h)))

            self.video_ctk_image = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(target_w, target_h))
            if hasattr(self, 'video_lbl'):
                self.video_lbl.configure(image=self.video_ctk_image)

        except queue.Empty:
            pass

        self.after(16, self._ui_update_loop)

    def _reset_buffer(self):
        self.current_word = ""
        if hasattr(self, 'buff_text'):
            self.buff_text.delete("1.0", "end")
        if hasattr(self, 'sug_strip'):
            self._update_suggestions()

    def on_closing(self):
        """Clean resource release upon window exit."""
        self.running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        self.destroy()


if __name__ == "__main__":
    app = ModernSignUI()
    app.mainloop()
