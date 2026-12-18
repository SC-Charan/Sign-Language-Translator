"""Verify that accuracy numbers in README.md match results/metrics.json."""

import json
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README_PATH = os.path.join(BASE_DIR, "README.md")
METRICS_PATH = os.path.join(BASE_DIR, "results", "metrics.json")


def main() -> int:
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(README_PATH, "r", encoding="utf-8") as f:
        readme = f.read()

    expected_acc = f"{metrics['overall_accuracy_pct']:.2f}%"
    expected_f1 = f"{metrics['macro_f1_pct']:.2f}%"

    pct_matches = re.findall(r"\d+\.\d+%(?![0-9A-Fa-f]{2})", readme)
    errors = []

    if "99.8%" in readme or "99.81%" in readme:
        errors.append("README.md still mentions legacy leaky accuracy (99.8% / 99.81%).")
    if expected_acc not in readme:
        errors.append(f"Expected held-out accuracy {expected_acc} not found in README.md.")
    if expected_f1 not in readme:
        errors.append(f"Expected macro F1 {expected_f1} not found in README.md.")

    unexpected = [p for p in pct_matches if p not in (expected_acc, expected_f1)]
    if unexpected:
        errors.append(f"Unexpected percentage(s) in README.md: {unexpected}")

    if errors:
        for err in errors:
            print(f"FAIL: {err}")
        return 1

    print(f"OK: README.md matches results/metrics.json (accuracy={expected_acc}, macro_f1={expected_f1}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
