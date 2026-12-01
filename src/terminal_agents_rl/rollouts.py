"""Atomic rollout identities and outcomes, independent of the execution backend."""

from dataclasses import dataclass, field
from math import isfinite


@dataclass(frozen=True)
class RolloutRequest[Input]:
    """One execution. Repeats use distinct IDs, even when inputs are identical."""

    id: str
    input: Input
    timeout_sec: float
    metadata: dict[str, str | int | float | bool | None] = field(default_factory=dict)
    """Caller-owned coordinates such as task name, repeat index, or retry_of."""

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("rollout ID must not be blank")
        if not isfinite(self.timeout_sec) or self.timeout_sec <= 0:
            raise ValueError("timeout_sec must be finite and positive")


@dataclass(frozen=True)
class Returned[Output]:
    """The backend returned a value; an episode may itself contain verifier errors."""

    request_id: str
    elapsed_sec: float
    value: Output


@dataclass(frozen=True)
class Failed:
    """Execution raised before returning a value. Cancellation is not a failure."""

    request_id: str
    elapsed_sec: float
    error_type: str
    message: str
    traceback: str
    deadline_exceeded: bool


type RolloutResult[Output] = Returned[Output] | Failed
