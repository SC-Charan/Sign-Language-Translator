import json
import os
import re
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERCEL_PATH = os.path.join(BASE_DIR, "vercel.json")
VERCELIGNORE_PATH = os.path.join(BASE_DIR, ".vercelignore")
WEB_APP_PATH = os.path.join(BASE_DIR, "web", "js", "app.js")


class TestDeployConfig(unittest.TestCase):
    def test_vercel_json_valid_and_has_required_headers(self):
        with open(VERCEL_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        self.assertIsNone(cfg.get("buildCommand"))
        self.assertEqual(cfg.get("outputDirectory"), "web")
        self.assertTrue(cfg.get("cleanUrls"))

        headers_by_source = {
            entry["source"]: {h["key"]: h["value"] for h in entry["headers"]}
            for entry in cfg.get("headers", [])
        }

        self.assertIn("/", headers_by_source)
        self.assertEqual(headers_by_source["/"].get("Cache-Control"), "no-cache")
        self.assertIn("/index.html", headers_by_source)
        self.assertEqual(headers_by_source["/index.html"].get("Cache-Control"), "no-cache")

        model_cc = headers_by_source.get("/model/(.*)", {}).get("Cache-Control", "")
        self.assertNotIn("immutable", model_cc)
        self.assertIn("must-revalidate", model_cc)

        root_headers = headers_by_source.get("/(.*)", {})
        self.assertIn("camera=(self)", root_headers.get("Permissions-Policy", ""))
        self.assertIn("https://cdn.jsdelivr.net", root_headers.get("Content-Security-Policy", ""))
        self.assertIn("'wasm-unsafe-eval'", root_headers.get("Content-Security-Policy", ""))

    def test_mediapipe_cdn_is_pinned_exact_version(self):
        with open(WEB_APP_PATH, "r", encoding="utf-8") as f:
            src = f.read()

        m = re.search(r'MEDIAPIPE_VERSION\s*=\s*"([^"]+)"', src)
        self.assertIsNotNone(m, "MEDIAPIPE_VERSION constant not found")
        version = m.group(1)
        self.assertRegex(version, r"^\d+\.\d+\.\d+$", f"Unpinned MediaPipe version: {version}")
        self.assertNotIn("latest", src)
        self.assertIn("@${MEDIAPIPE_VERSION}", src)

    def test_vercelignore_excludes_python_entrypoint(self):
        self.assertTrue(os.path.exists(VERCELIGNORE_PATH), ".vercelignore missing")
        with open(VERCELIGNORE_PATH, "r", encoding="utf-8") as f:
            lines = {ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")}
        self.assertTrue("/*.py" in lines or "/app.py" in lines)
        self.assertIn("/requirements.txt", lines)
        self.assertNotIn("/web/", lines)
        self.assertNotIn("hand_landmarker.task", lines)  # must be /hand_landmarker.task so web/model/ is kept


if __name__ == "__main__":
    unittest.main()
