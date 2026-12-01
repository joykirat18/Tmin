# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["textual>=1,<9", "pyzstd>=0.16"]
# ///
"""Run with uv run scripts/view-training.py EXPERIMENT_OR_RUN_DIRECTORY."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from terminal_agents_rl.viewer.app import main

main()
