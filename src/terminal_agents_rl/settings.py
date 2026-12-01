"""Where this project keeps things, and how to override it.

Every knob here is environment-overridable with a ``TARL_`` prefix (or an entry
in the gitignored root ``.env``), so a run can be redirected without editing
code or threading paths through call sites.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Project-wide paths and defaults."""

    model_config = SettingsConfigDict(env_prefix="TARL_", env_file=".env", extra="ignore")

    workspace: Path = Field(
        default=Path("workspace"),
        description="Gitignored home for checkpoints, datasets, logs, and trial output.",
    )

    @property
    def runs_dir(self) -> Path:
        """One directory per training run."""
        return self.workspace / "runs"

    @property
    def trials_dir(self) -> Path:
        """Harbor job output (oracle runs, evaluations)."""
        return self.workspace / "trials"

    def prepare(self) -> Settings:
        """Create the directories a run is about to write into."""
        for path in (self.workspace, self.runs_dir, self.trials_dir):
            path.mkdir(parents=True, exist_ok=True)
        return self


@lru_cache(maxsize=1)
def settings() -> Settings:
    return Settings()
