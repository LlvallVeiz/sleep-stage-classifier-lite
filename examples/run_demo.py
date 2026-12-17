"""Run the full demo pipeline and print the evaluation report.

Usage (from the repository root):
    PYTHONPATH=src python examples/run_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sleep_stage_classifier_lite.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["demo"]))
