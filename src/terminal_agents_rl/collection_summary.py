"""Immutable observations and pure task aggregation, without storage or backends."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite
from statistics import median

from terminal_agents_rl.verifier_result import VerifierRecord


@dataclass(frozen=True)
class Issue:
    kind: str
    message: str


@dataclass(frozen=True)
class Measurement:
    phase: str
    seconds: float

    def __post_init__(self) -> None:
        if not isfinite(self.seconds) or self.seconds < 0:
            raise ValueError("duration must be finite and nonnegative")


@dataclass(frozen=True)
class Assessment:
    """Backend interpretation. A missing score is distinct from a scored zero."""

    reward: float | None
    issues: tuple[Issue, ...] = ()
    timings: tuple[Measurement, ...] = ()
    verifier: VerifierRecord | None = None

    def __post_init__(self) -> None:
        if self.reward is not None and not isfinite(self.reward):
            raise ValueError("reward must be finite or absent")


@dataclass(frozen=True)
class Cell:
    request_id: str
    repeat: int
    assessment: Assessment | None
    elapsed_sec: float | None
    execution_failed: bool = False
    deadline_exceeded: bool = False


@dataclass(frozen=True)
class Distribution:
    count: int
    minimum: float
    median: float
    maximum: float


def distribution(values: tuple[float, ...]) -> Distribution | None:
    if not values:
        return None
    return Distribution(len(values), min(values), median(values), max(values))


@dataclass(frozen=True)
class TaskSummary:
    task: str
    cells: tuple[Cell, ...]

    @property
    def requested(self) -> int:
        return len(self.cells)

    @property
    def completed(self) -> int:
        return sum(cell.assessment is not None for cell in self.cells)

    @property
    def pending(self) -> int:
        return self.requested - self.completed

    @property
    def rewards(self) -> tuple[float, ...]:
        return tuple(
            cell.assessment.reward
            for cell in self.cells
            if cell.assessment is not None and cell.assessment.reward is not None
        )

    @property
    def scored(self) -> int:
        return len(self.rewards)

    @property
    def unscorable(self) -> int:
        return self.completed - self.scored

    @property
    def verification_statuses(self) -> tuple[tuple[str, int], ...]:
        """Only explicit provenance establishes verification; old records are unknown."""
        counts = Counter(
            cell.assessment.verifier.status if cell.assessment.verifier else "unknown"
            for cell in self.cells
            if cell.assessment is not None
        )
        return tuple(sorted(counts.items()))

    @property
    def issues(self) -> tuple[tuple[str, int], ...]:
        # Count affected cells, not duplicate episode/trace copies of one error.
        counts = Counter(
            kind
            for cell in self.cells
            if cell.assessment is not None
            for kind in {issue.kind for issue in cell.assessment.issues}
        )
        return tuple(sorted(counts.items()))

    def durations(self, phase: str = "elapsed") -> Distribution | None:
        """Observed samples only; count exposes missing phase measurements."""
        if phase == "elapsed":
            return distribution(
                tuple(c.elapsed_sec for c in self.cells if c.elapsed_sec is not None)
            )
        return distribution(
            tuple(
                timing.seconds
                for cell in self.cells
                if cell.assessment is not None
                for timing in cell.assessment.timings
                if timing.phase == phase
            )
        )


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace("|", "&#124;")
        .replace("\n", " ")
        .replace("\r", " ")
    )


def _duration_text(stats: Distribution | None) -> str:
    return "—" if stats is None else f"{stats.median:.1f} / {stats.maximum:.1f}"


def render_summary(tasks: tuple[TaskSummary, ...]) -> str:
    """Compact Markdown; durations are median / maximum seconds, not wall time."""
    lines = [
        "| Task | Done / requested | Pending | Scored | Unscorable | Rewards (count) | Elapsed s p50 / max | Issues (cells) |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    for task in tasks:
        rewards = (
            ", ".join(
                f"{value:g} × {count}" for value, count in sorted(Counter(task.rewards).items())
            )
            or "—"
        )
        issues = ", ".join(f"{_escape(kind)} × {count}" for kind, count in task.issues) or "—"
        lines.append(
            f"| {_escape(task.task)} | {task.completed} / {task.requested} | {task.pending} | "
            f"{task.scored} | {task.unscorable} | {rewards} | {_duration_text(task.durations())} | {issues} |"
        )
    return "\n".join(lines)
