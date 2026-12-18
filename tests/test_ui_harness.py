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
            self.assertIsNotNone(app.textbox)
            self.assertIsNotNone(app.gauge_canvas)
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
        app.geometry("1400x860+40+40")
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
