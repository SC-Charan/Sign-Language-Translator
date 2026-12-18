import json
import os
import unittest

from scripts.gen_parity_fixtures import FIXTURE_PATH, build_fixtures


class TestParityFixtures(unittest.TestCase):
    def test_parity_fixtures_are_up_to_date(self):
        self.assertTrue(os.path.exists(FIXTURE_PATH), "tests/fixtures/parity.json is missing")
        with open(FIXTURE_PATH, "r", encoding="utf-8") as f:
            checked_in = json.load(f)
        fresh = build_fixtures()
        self.assertEqual(checked_in, fresh, "parity.json is stale; run python scripts/gen_parity_fixtures.py")


if __name__ == "__main__":
    unittest.main()
