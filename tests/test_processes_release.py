"""Verify the independently runnable v2 files before checking the paper's comparisons."""
import subprocess
import sys
from pathlib import Path

S1 = Path(__file__).resolve().parents[1] / "processes"


def test_release_integrity():
    subprocess.run([sys.executable, "-B", "reproduce.py", "--verify"], cwd=S1, check=True)


def test_manuscript_numbers():
    subprocess.run([sys.executable, "-B", "paper_checks.py"], cwd=S1, check=True)

