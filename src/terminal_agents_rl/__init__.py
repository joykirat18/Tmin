"""Reinforcement-learning tools for terminal-based agents."""

import os

# TRL's Harbor integration lives under `trl.experimental` and warns on import.
# We depend on it deliberately and pin TRL, so the warning is noise here.
os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")

__version__ = "0.1.0"
