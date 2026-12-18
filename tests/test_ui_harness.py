import os
import time
import unittest
from unittest.mock import patch

import numpy as np

try:
    import tkinter as tk
    import app as app_mod
    _TK_AVAILABLE = True
except Exception:
    _TK_AVAILABLE = False


class FakeCamera:
    """Synthetic camera yielding BGR frames without opening a real webcam."""

    def __init__(self, width: int = 640, height: int = 480):
        self.width = width
        self.height = height
        self.opened = True

    def isOpened(self) -> bool:
        return self.opened

    def read(self):
        if not self.opened:
            return False, None
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:, :] = (18, 24, 38)
        return True, frame

    def release(self):
        self.opened = False


class StubEngine:
    """Stub SignEngine returning fixed predictions for headless UI testing."""

    def __init__(self, char: str = "A", conf: float = 0.92):
        self.model = object()
        self.detector = object()
        self.ready = True
        self._char = char
        self._conf = conf

    def infer(self, frame):
        top3 = [(self._char, self._conf), ("S", 0.05), ("T", 0.03)]
        return self._char, self._conf, top3, None, 12.0, None

    @staticmethod
    def draw_skeleton(frame, multi_landmarks, conf: float = 1.0):
        pass


def _can_create_tk_root() -> bool:
    if not _TK_AVAILABLE:
        return False
    try:
        r = tk.Tk()
        r.withdraw()
        r.destroy()
        return True
    except Exception:
        return False


_CAN_TK = _can_create_tk_root()


@unittest.skipUnless(_CAN_TK, "Tkinter display unavailable in this environment")
class TestUIHarness(unittest.TestCase):
    def test_app_instantiates_with_fake_camera_and_stub_engine(self):
        app = app_mod.App(engine=StubEngine(), camera_factory=lambda idx: FakeCamera())
        try:
            app.withdraw()
            for _ in range(5):
                app.update_idletasks()
                app.update()
                time.sleep(0.02)
            self.assertTrue(app.running)
            for attr in (
                "textbox", "gauge_canvas", "conf_bar", "sb_cam_lbl",
                "sb_model_lbl", "sb_tts_lbl", "shortcut_hint", "error_banner",
            ):
                self.assertIsNotNone(getattr(app, attr))
        finally:
            app._quit()

    def test_update_prediction_display_updates_letter_and_confidence(self):
        app = app_mod.App(engine=StubEngine(), camera_factory=lambda idx: FakeCamera())
        try:
            app.withdraw()
            app.update_prediction_display(
                "K", 0.88, 0.5, "Index & middle up",
                top3=[("K", 0.88), ("V", 0.08), ("U", 0.04)],
            )
            self.assertEqual(app.gauge_canvas.itemcget(app.gauge_letter, "text"), "K")
            self.assertEqual(app.conf_lbl.cget("text"), "88 %")
            self.assertEqual(app.hint_lbl.cget("text"), "Index & middle up")
        finally:
            app._quit()

    def test_buffer_actions_bksp_clear_speak(self):
        app = app_mod.App(engine=StubEngine(), camera_factory=lambda idx: FakeCamera())
        try:
            app.withdraw()
            app.textbox.insert("insert", "AB")
            app.current_word = "ab"
            app._bksp()
            self.assertEqual(app.textbox.get("1.0", "end-1c"), "A")
            self.assertEqual(app.current_word, "a")

            with patch.object(app_mod.TTS, "speak") as mock_speak:
                app._speak()
                mock_speak.assert_called_once_with("A")

            app._clear()
            self.assertEqual(app.textbox.get("1.0", "end-1c"), "")
            self.assertEqual(app.current_word, "")
        finally:
            app._quit()

    def test_error_banner_and_status_bar_update_on_failure(self):
        app = app_mod.App(engine=StubEngine(), camera_factory=lambda idx: FakeCamera())
        try:
            app.withdraw()
            app._show_error_banner("Webcam not found")
            app.update_status(cam_state="ERROR", model_ready=False, platform="linux")
            self.assertIn("Webcam not found", app.error_banner.cget("text"))
            self.assertEqual(app.sb_cam_lbl.cget("text"), "CAM: ERROR")
            self.assertEqual(app.sb_model_lbl.cget("text"), "MODEL: MISSING")
            self.assertEqual(app.sb_tts_lbl.cget("text"), "TTS: Disabled (linux)")
        finally:
            app._quit()


def capture_window_screenshot(out_path: str, char: str = "A", conf: float = 0.92) -> bool:
    """Instantiate App with FakeCamera + StubEngine, pump frames, and capture via ImageGrab."""
    if not _CAN_TK:
        return False
    from PIL import ImageGrab

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    app = app_mod.App(engine=StubEngine(char=char, conf=conf), camera_factory=lambda idx: FakeCamera())
    try:
        app.geometry("1280x720+20+20")
        app.deiconify()
        app.lift()
        for _ in range(8):
            app.update_idletasks()
            app.update()
            time.sleep(0.03)
        x = app.winfo_rootx()
        y = app.winfo_rooty()
        w = app.winfo_width()
        h = app.winfo_height()
        if w < 100 or h < 100:
            return False
        img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
        img.save(out_path)
        return True
    finally:
        app._quit()


if __name__ == "__main__":
    unittest.main()
