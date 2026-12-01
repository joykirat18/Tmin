"""Strict reward artifacts and versioned verifier provenance, independent of execution."""

from math import isfinite
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

INFO_KEY = "tarl_verifier"
MAX_REWARD_BYTES = 1024 * 1024
type Scores = float | dict[str, float]
type RewardSource = Literal["reward.json", "reward.txt"]

_JSON = TypeAdapter(
    float | Annotated[dict[str, float], Field(min_length=1)],
    config=ConfigDict(strict=True, allow_inf_nan=False),
)


class VerifierRecord(BaseModel):
    """A valid score does not require exit zero; some test runners exit one on rejection."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    version: Literal[1] = 1
    status: Literal["running", "completed", "failed", "cancelled", "skipped"]
    reason: str | None = None
    exit_code: int | None = None
    reward_source: RewardSource | None = None
    duration_sec: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    stdout_tail: str = ""
    stderr_tail: str = ""
    # Runs of test.sh; the second follows a first that left no reward value.
    attempts: int = Field(default=1, ge=1)
    # Disk usage and /logs/verifier listing taken before that second run.
    retry_diagnostics: str | None = None


def parse_reward(payload: bytes, source: RewardSource) -> Scores:
    """No fallback values, coercion of JSON strings/bools, or non-finite scores."""
    if len(payload) > MAX_REWARD_BYTES:
        raise ValueError("reward artifact exceeds size limit")
    if source == "reward.json":
        return _JSON.validate_json(payload)
    score = float(payload.decode().strip())
    if not isfinite(score):
        raise ValueError("reward must be finite")
    return score
