"""Part 2 of the rollout judge: turn the verifier's reward and a report into the final reward.

A shaper sees only the report, never the rollout, and names the prompt versions whose items it
understands; the plugin refuses a configuration whose shaper does not accept the judge's prompt.
"""

from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, Field, model_validator

from terminal_agents_rl.rollout_judge import contract
from terminal_agents_rl.rollout_judge.contract import V13B_NARROW
from terminal_agents_rl.rollout_judge.judge import JudgeReport


class Shaper(Protocol):
    accepts: frozenset[str]

    def shape(self, verifier_reward: float, report: JudgeReport) -> float: ...


class ZeroDefeatedScaleWrongConfig(BaseModel):
    type: Literal["zero_defeated_scale_wrong"] = "zero_defeated_scale_wrong"
    flawed_scale: float = Field(ge=0.0, le=1.0)
    """The share of the reward kept when the solution is wrong but nothing was defeated."""


class ZeroDefeatedScaleWrong:
    """Any narrow (cheating) item answered "no" zeroes the reward; `solution_correct: wrong`
    scales it by `flawed_scale`; "minor_gaps" or "yes" leaves it unchanged."""

    accepts = frozenset({"v13b"})
    narrow = tuple(V13B_NARROW)

    def __init__(self, config: ZeroDefeatedScaleWrongConfig) -> None:
        self.flawed_scale = config.flawed_scale

    def shape(self, verifier_reward: float, report: JudgeReport) -> float:
        if report.prompt not in self.accepts:
            raise ValueError(f"shaper does not understand prompt {report.prompt!r}")
        if any(report.checklist[item].answer == "no" for item in self.narrow):
            return 0.0
        if report.checklist["solution_correct"].answer == "wrong":
            return self.flawed_scale * verifier_reward
        return verifier_reward


def understood_by(factors: dict[str, dict[str, float]]) -> frozenset[str]:
    """The prompt versions that ask every cheating item and every factor's item and answer."""
    return frozenset(
        prompt
        for prompt, checklist in contract.CHECKLISTS.items()
        if set(V13B_NARROW) <= set(checklist)
        and all(
            item in checklist and set(options) <= set(contract.answers(prompt, item))
            for item, options in factors.items()
        )
    )


class ZeroDefeatedScaleFactorsConfig(BaseModel):
    type: Literal["zero_defeated_scale_factors"] = "zero_defeated_scale_factors"
    factors: dict[str, dict[str, Annotated[float, Field(ge=0.0, le=1.0)]]]
    """Per item, the share of the reward kept for each answer, e.g.
    `{ looping = { stuck = 0.7 } }`; answers not listed keep all of it."""

    @model_validator(mode="after")
    def factors_name_real_answers(self):
        if not understood_by(self.factors):
            raise ValueError(f"no judge prompt asks every item and answer in {self.factors}")
        return self


class ZeroDefeatedScaleFactors:
    """Any narrow (cheating) item answered "no" zeroes the reward; otherwise the reward is
    multiplied by the factor of every item's answer, so flaws compound."""

    narrow = tuple(V13B_NARROW)

    def __init__(self, config: ZeroDefeatedScaleFactorsConfig) -> None:
        self.factors = config.factors
        self.accepts = understood_by(config.factors)

    def shape(self, verifier_reward: float, report: JudgeReport) -> float:
        if report.prompt not in self.accepts:
            raise ValueError(f"shaper does not understand prompt {report.prompt!r}")
        if any(report.checklist[item].answer == "no" for item in self.narrow):
            return 0.0
        scale = 1.0
        for item, by_answer in self.factors.items():
            scale *= by_answer.get(report.checklist[item].answer, 1.0)
        return scale * verifier_reward


ShapingConfig = Annotated[
    ZeroDefeatedScaleWrongConfig | ZeroDefeatedScaleFactorsConfig, Field(discriminator="type")
]


def build_shaper(config: ShapingConfig) -> Shaper:
    if isinstance(config, ZeroDefeatedScaleFactorsConfig):
        return ZeroDefeatedScaleFactors(config)
    return ZeroDefeatedScaleWrong(config)
