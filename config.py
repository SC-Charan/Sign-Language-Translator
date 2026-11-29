"""
config.py — Persistent User Settings Manager
Saves/loads camera, recognition thresholds, and UX preferences to JSON.
"""

import os
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    _PATH = os.path.join(BASE_DIR, "user_config.json")
    _DEFAULTS = {
        "camera_index":     0,
        "mirror":           True,
        "hold_frames":      9,
        "min_confidence":   0.55,  # minimum confidence required to commit a letter
        "auto_space":       True,
        "auto_space_delay": 1.4,   # seconds of no-hand before inserting space
        "repeat_cooldown":  1.0,   # seconds of holding same sign to commit double letter
    }

    def __init__(self):
        self._d = dict(self._DEFAULTS)
        self._load()

    def _load(self):
        try:
            with open(self._PATH, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    self._d.update(loaded)
        except Exception:
            pass

    def save(self):
        try:
            with open(self._PATH, "w", encoding="utf-8") as f:
                json.dump(self._d, f, indent=2)
        except Exception:
            pass

    def get(self, key):
        return self._d.get(key, self._DEFAULTS.get(key))

    def set(self, key, val):
        self._d[key] = val
        self.save()

    def reset(self):
        self._d = dict(self._DEFAULTS)
        self.save()
