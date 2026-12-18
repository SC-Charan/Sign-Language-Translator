import os
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import cv2

import app as app_mod
import backend


class TestStartupAndPlatform(unittest.TestCase):
    def test_missing_model_reports_file_and_fix(self):
        with tempfile.TemporaryDirectory() as td:
            m_path = os.path.join(td, "model.p")
            t_path = os.path.join(td, "hand_landmarker.task")
            open(t_path, "wb").close()
            fake_engine = types.SimpleNamespace(model=None, detector=object())
            msg = app_mod.check_startup_requirements(fake_engine, m_path, t_path)
            self.assertIn("model.p", msg)
            self.assertIn("train_model.py", msg)
            self.assertNotIn("hand_landmarker.task", msg)

    def test_missing_landmarker_reports_file(self):
        with tempfile.TemporaryDirectory() as td:
            m_path = os.path.join(td, "model.p")
            t_path = os.path.join(td, "hand_landmarker.task")
            open(m_path, "wb").close()
            fake_engine = types.SimpleNamespace(model=object(), detector=None)
            msg = app_mod.check_startup_requirements(fake_engine, m_path, t_path)
            self.assertIn("hand_landmarker.task", msg)
            self.assertNotIn("model.p", msg)

    def test_camera_open_failure_shows_error_banner(self):
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = False

        dummy_self = MagicMock()
        dummy_self.running = False
        dummy_self.cam_idx = 0
        dummy_self.engine = types.SimpleNamespace(model=object(), detector=object())
        dummy_self._camera_factory = lambda idx: app_mod.open_camera(idx)

        with patch.object(app_mod.cv2, "VideoCapture", return_value=fake_cap), \
             patch.object(app_mod, "check_startup_requirements", return_value=""):
            app_mod.App._start(dummy_self)

        dummy_self._show_error_banner.assert_called_once()
        banner_msg = dummy_self._show_error_banner.call_args[0][0]
        self.assertIn("Webcam", banner_msg)
        dummy_self.nav_status.configure.assert_called_with(text="● CAM ERROR", text_color=app_mod.C.RED)

    def test_linux_skips_sapi_tts_and_cap_dshow(self):
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        with patch.object(backend.sys, "platform", "linux"), \
             patch.object(backend.subprocess, "run") as mock_run:
            backend.TTS.speak("hello")
            mock_run.assert_not_called()

        mock_vc = MagicMock(return_value=fake_cap)
        app_mod.open_camera(0, platform="linux", video_capture=mock_vc)
        mock_vc.assert_called_once_with(0)

    def test_win32_uses_sapi_tts_and_cap_dshow(self):
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True

        class ImmediateThread:
            def __init__(self, target=None, daemon=None):
                self._target = target
            def start(self):
                if self._target:
                    self._target()

        with patch.object(backend.sys, "platform", "win32"), \
             patch.object(backend.threading, "Thread", ImmediateThread), \
             patch.object(backend.subprocess, "run") as mock_run:
            backend.TTS.speak("hello")
            mock_run.assert_called_once()
            cmd_args = mock_run.call_args[0][0]
            self.assertIn("SAPI.SpVoice", " ".join(cmd_args))

        mock_vc = MagicMock(return_value=fake_cap)
        app_mod.open_camera(0, platform="win32", video_capture=mock_vc)
        mock_vc.assert_called_once_with(0, cv2.CAP_DSHOW)


if __name__ == "__main__":
    unittest.main()
