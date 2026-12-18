import unittest
from unittest.mock import patch

import backend
from backend import Debouncer


class TestDebouncer(unittest.TestCase):
    def setUp(self):
        self.now = [100.0]
        self.patcher = patch.object(backend.time, "time", side_effect=lambda: self.now[0])
        self.patcher.start()
        self.deb = Debouncer(window=9, min_votes=5)

    def tearDown(self):
        self.patcher.stop()

    def test_no_hand_resets_state(self):
        self.deb.update("A", 0.90, True, req_frames=9, min_conf=0.55, repeat_cooldown=1.0)
        disp, prog, committed, note = self.deb.update(
            None, 0.0, False, req_frames=9, min_conf=0.55, repeat_cooldown=1.0
        )
        self.assertIsNone(disp)
        self.assertEqual(prog, 0.0)
        self.assertIsNone(committed)
        self.assertEqual(note, "Show a hand sign to begin")

    def test_requires_min_votes_and_confidence_before_commit(self):
        # 4 votes (< min_votes=5) should not commit
        for _ in range(4):
            _, _, committed, _ = self.deb.update("A", 0.90, True, req_frames=9, min_conf=0.55, repeat_cooldown=1.0)
            self.assertIsNone(committed)

        # Low-confidence frames (< 0.55) should not commit even with >= 5 votes
        for _ in range(9):
            _, _, committed, note = self.deb.update("A", 0.40, True, req_frames=9, min_conf=0.55, repeat_cooldown=1.0)
            self.assertIsNone(committed)
            self.assertIn("Hold clearer", note)

    def test_commits_after_req_frames_and_respects_repeat_cooldown(self):
        # 4 warmup frames to reach min_votes=5 on frame 5, then 9 frames to reach req_frames=9
        committed_chars = []
        for _ in range(15):
            self.now[0] += 0.03
            _, _, c, _ = self.deb.update("B", 0.85, True, req_frames=9, min_conf=0.55, repeat_cooldown=1.0)
            if c:
                committed_chars.append(c)
        self.assertEqual(committed_chars, ["B"])

        # Holding < 1.0 s cooldown must not commit again
        self.now[0] += 0.5
        _, _, c, note = self.deb.update("B", 0.85, True, req_frames=9, min_conf=0.55, repeat_cooldown=1.0)
        self.assertIsNone(c)
        self.assertIn("Hold steady", note)

        # Advancing >= 1.0 s cooldown allows a second commit after req_frames=9
        self.now[0] += 0.6
        second_commits = []
        for _ in range(10):
            self.now[0] += 0.03
            _, _, c, _ = self.deb.update("B", 0.85, True, req_frames=9, min_conf=0.55, repeat_cooldown=1.0)
            if c:
                second_commits.append(c)
        self.assertEqual(second_commits, ["B"])


if __name__ == "__main__":
    unittest.main()
