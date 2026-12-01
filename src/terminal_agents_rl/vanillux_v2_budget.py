"""Monotonic budgets and audit records for the opt-in Vanillux v2 loop."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Literal

from pydantic import BaseModel, Field, FiniteFloat, model_validator

from terminal_agents_rl import vanillux

INFO_KEY = "vanillux_v2"
KILL_GRACE_SEC = 10

#: Endings where a budget ran out rather than the episode breaking; only these
#: are eligible for auto-submission.
EXHAUSTED = ("turn_limit", "time_limit", "context_limit")

#: Said when an unsubmitted episode is graded, in place of the zero-reward threat.
GRADED_AS_IS = "Work left unfinished at the deadline is graded as it stands."


class BudgetConfig(BaseModel):
    submission_mode: Literal["exact_command", "output_marker"] = "exact_command"
    """Opt-in TMax parity: execute commands and recognize the marker in their output.

    TMax accepts the marker anywhere in combined stdout/stderr. This also accepts
    incidental marker output; it is a compatibility contract, not intent parsing.
    """
    context_window_tokens: int | None = Field(None, ge=512)
    context_warning_tokens: int = Field(16384, ge=0)
    """Warn once when this many tokens of context remain; 0 never warns.

    Evaluations use 0: a warning appended right after another user message
    makes the train client re-render the whole history, dropping earlier
    reasoning.
    """
    context_response_tokens: int = Field(1024, ge=128)
    # TMax uses 64 turns; v2 also counts the explicit submission turn.
    max_steps: int = Field(64, ge=1)
    agent_budget_sec: FiniteFloat = Field(1140, gt=0)
    # Historical config name: now a warning threshold, not a submission reserve.
    final_response_sec: FiniteFloat = Field(120, gt=0)
    cleanup_reserve_sec: FiniteFloat = Field(30, gt=0)
    command_overhead_sec: FiniteFloat = Field(5, gt=0)
    command_timeout_sec: int = Field(180, ge=1, le=280)
    auto_submit: bool = False
    """Grade an episode whose turn, time or context budget ran out before it submitted.

    Off, such an episode scores zero and its verifier never runs. On, the work left
    in the sandbox is graded, ``auto_submitted`` records that no submission was made,
    and the warnings stop claiming that an unsubmitted episode scores zero. An
    infrastructure error is never auto-submitted: its sandbox state is unknown.
    """
    model_retries: int = Field(0, ge=0)
    """Client retries for a failed generation.

    Zero means no retry can hide a provider failure. A full finetune broadcasts the
    whole model, and the engines refuse requests while it loads; with zero retries
    most in-flight episodes die there (e2026_09_19_subgoal_rl). The local deadline
    still bounds every retry, since ``ask`` runs inside ``budget.model_timeout()``.
    """
    max_output_chars: int | None = Field(None, ge=200)
    """Cap each command's output at this many characters, keeping its head and tail,
    and tell the model how to read the rest (``verifiers_harness_v2.TRUNCATED``).

    None keeps TMax's 10,000 and its hint. The context window is counted in tokens,
    and digits, hex and raw bytes cost about one token per character, so at a 32K
    window one output at TMax's cap can take 40% of the usable context.
    """

    @model_validator(mode="after")
    def validate_reserves(self):
        if self.context_window_tokens is not None:
            warning = self.context_warning_tokens or self.context_response_tokens + 1
            if not self.context_response_tokens < warning < self.context_window_tokens:
                raise ValueError(
                    "context response allowance must be below warning and window sizes"
                )
        required = self.final_response_sec + KILL_GRACE_SEC + self.command_overhead_sec + 1
        if self.agent_budget_sec <= required:
            raise ValueError("agent budget must exceed final response and command reserves")
        return self


@dataclass
class Budget:
    config: BudgetConfig
    clock: Callable[[], float] = time.monotonic
    started: float = field(init=False)
    model_seconds: float = 0
    tool_seconds: float = 0
    generated_tokens: int = 0
    reasoning_tokens: int | None = None
    warnings: list[dict] = field(default_factory=list)
    commands: list[dict] = field(default_factory=list)
    ending: str = "infrastructure_error"
    submitted: bool = False
    auto_submitted: bool = False
    context: object | None = None

    def __post_init__(self):
        self.started = self.clock()

    @property
    def elapsed(self):
        return self.clock() - self.started

    @property
    def remaining(self):
        return max(0.0, self.config.agent_budget_sec - self.elapsed)

    def final_action(self, step):
        return step == self.config.max_steps - 1

    def model_timeout(self):
        return self.remaining

    def command_timeout(self):
        available = self.remaining - KILL_GRACE_SEC - self.config.command_overhead_sec
        return max(0, min(self.config.command_timeout_sec, int(available)))

    def warn(self, messages, step):
        final = self.final_action(step)
        if not final and (
            self.remaining > self.config.final_response_sec
            or any(w["kind"] == "time" for w in self.warnings)
        ):
            return
        kind = "turn" if final else "time"
        self.warnings.append({"elapsed_sec": self.elapsed, "step": step + 1, "kind": kind})
        messages.append(
            {"role": "user", "content": self.final_warning() if final else self.time_warning()}
        )

    # The two warning texts are methods so a harness with a different submission
    # action can replace them without reimplementing the budget accounting above.
    # A turn-exhaustion warning must not quote the seconds left: the budget that
    # ran out is turns, and a large remaining-time figure reads as permission to
    # keep working. Policies took that permission and forfeited the reward.
    def final_warning(self):
        if self.config.auto_submit:
            return (
                "This is your final turn. Submit now using exactly "
                f"`echo {vanillux.SUBMIT_MARKER}` in the bash tool and run nothing else. "
                "Any further work would be cut off unfinished."
            )
        return (
            "This is your final turn and you must submit. Submit now using exactly "
            f"`echo {vanillux.SUBMIT_MARKER}` in the bash tool and run nothing else. "
            "Without explicit submission your reward is zero."
        )

    def time_warning(self):
        consequence = (
            GRADED_AS_IS
            if self.config.auto_submit
            else "Without explicit submission your reward is zero."
        )
        return (
            "Time warning: you may continue working; submit before the deadline "
            f"using exactly `echo {vanillux.SUBMIT_MARKER}` in the bash tool. "
            f"You have at most {self.remaining:.1f} seconds remaining. {consequence}"
        )

    def finalize(self):
        """Mark an exhausted, unsubmitted episode gradeable when auto-submission is on.

        ``submitted`` keeps meaning an explicit submission and ``ending`` keeps
        saying why the episode stopped; ``auto_submitted`` is the separate grade gate.
        """
        if self.submitted or not self.config.auto_submit or self.ending not in EXHAUSTED:
            return
        self.auto_submitted = True

    def record_usage(self, usage):
        if usage is None:
            return
        self.generated_tokens += usage.completion_tokens or 0
        details = getattr(usage, "completion_tokens_details", None)
        reasoning = getattr(details, "reasoning_tokens", None)
        if reasoning is not None:
            self.reasoning_tokens = (self.reasoning_tokens or 0) + reasoning

    #: Where this budget's outcome lands on the trace, and the prefix its metrics
    #: carry. A harness reusing this accounting under a different submission
    #: contract overrides it, so its taskset can tell the two apart.
    info_key = INFO_KEY

    def outcome(self, elapsed):
        return {
            "version": 2,
            "submission_mode": self.config.submission_mode,
            "termination_reason": self.ending,
            "submitted": self.submitted,
            "auto_submitted": self.auto_submitted,
            "elapsed_sec": elapsed,
            "model_sec": self.model_seconds,
            "tool_sec": self.tool_seconds,
            "generated_tokens": self.generated_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "warnings": self.warnings,
            "commands": self.commands,
            "context": self.context.audit if self.context else [],
        }

    def measurements(self, elapsed):
        return {
            "submitted": self.submitted,
            "auto_submitted": self.auto_submitted,
            "time_limit": self.ending == "time_limit",
            "turn_limit": self.ending == "turn_limit",
            "context_limit": self.ending == "context_limit",
            "elapsed_sec": elapsed,
            "model_fraction": self.model_seconds / elapsed if elapsed else 0,
            "tool_fraction": self.tool_seconds / elapsed if elapsed else 0,
            "generated_tokens": self.generated_tokens,
        }

    def record(self, trace):
        elapsed = self.elapsed
        trace.info[self.info_key] = self.outcome(elapsed)
        trace.record_metrics(
            {f"{self.info_key}/{name}": value for name, value in self.measurements(elapsed).items()}
        )
