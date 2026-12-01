"""A small active task pool, refilled from a large reserve as tasks resolve.

Prime-RL's own ``DifficultyPoolSampler`` weights every task it was given by the
mean of that task's *latest* group. Two things about that do not suit a long
run over a corpus.

The first is the estimate. One group of eight at a 60% task is all-success
about 1.7% of the time and all-failure about 0.3% of the time, and either
verdict overwrites whatever the previous twenty groups established. Tasks
therefore flicker between pools. This sampler accumulates successes and trials
instead and reads a Beta-Binomial posterior, so a task's standing reflects
every group it has ever run and moves in proportion to the evidence.

The second is the pool itself. Down-weighting a solved task to 0.2 still
returns to it, and a fixed task list cannot grow. Here a task that the policy
has demonstrably mastered -- or that it cannot touch at all -- is *retired*,
and a fresh one is drawn from a reserve to take its place. The active pool
stays a constant size, and the corpus flows through it.

That retirement is also the run's progress signal. Mean reward over an adaptive
pool is close to uninformative, because the pool is continuously re-weighted
toward whatever the policy cannot yet do; a rising mean and a falling one are
both consistent with learning. The count of tasks *graduated* out of the pool
is not: it only goes up, and it only goes up when the policy starts solving
things it could not solve before.
"""

from __future__ import annotations

import contextlib
import random
from collections.abc import Iterator, Sequence
from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, model_validator

from terminal_agents_rl.task_priority import beta_posterior_mean

#: Why a task left the active pool.
GRADUATED = "graduated"
EXHAUSTED = "exhausted"
CAPPED = "capped"


@lru_cache(maxsize=1)
def config_class():
    """Built against the installed prime-rl, as the sibling registrations are.

    Cached: the config class is a union member and the discriminator target of
    an isinstance check, so a second copy of it would parse and then not match.
    """
    from prime_rl.utils.config import BaseConfig

    class StreamingPoolSamplerConfig(BaseConfig):
        type: Literal["streaming_pool"] = "streaming_pool"

        active: int = Field(32, ge=1)
        """Tasks sampled from at any one time."""

        graduate_above: float = Field(0.85, gt=0.0, le=1.0)
        """Retire a task once its posterior success rate exceeds this."""

        retire_below: float = Field(0.05, ge=0.0, lt=1.0)
        """Retire a task once its posterior success rate falls below this.

        A task the policy never solves yields an all-failure group every time,
        which carries no advantage and costs a full batch of episodes to
        discover. Retiring it is not a judgement that it is unsolvable, only
        that it is not teaching this policy anything right now.
        """

        min_trials: int = Field(16, ge=1)
        """Rollouts a task needs before it may be retired at all.

        The guard against acting on the posterior's prior. At group size eight
        this is two groups, so no single unlucky or lucky group can retire a
        task on its own.
        """

        max_trials: int | None = Field(None, ge=1)
        """Retire a task after this many rollouts, whatever its pass rate.

        Graduation and exhaustion only remove tasks that have gone dead. A task
        that plateaus just under ``graduate_above`` never does, and the pool
        goes on drilling it: in the Unhardened-Verifier run, 48 of 64 active tasks sat at 13-15/16
        for five to ten visits. A cap rotates them out. None means no cap.
        """

        score_by: Literal["reward", "solved"] = "reward"
        """What counts as a task's success: the trainer's reward, or the verifier's.

        With a judge in the reward the two differ. A task-rubric judge gives a
        pass 0.4-1 and a fail 0-0.3, so on the reward a task passed every time
        can sit near 0.8 and never graduate, and one failed every time near 0.15
        and never retire. "solved" reads the verifier's reward instead, so the
        pool rotates as it would without the judge; training still uses the
        trainer's reward.
        """

        alpha: float = Field(1.0, gt=0.0)
        beta: float = Field(1.0, gt=0.0)
        """Beta prior over a task's success rate. The default is uniform."""

        decay: float = Field(1.0, gt=0.0, le=1.0)
        """Weight kept by a task's earlier evidence each time a new group lands.

        At 1.0 every rollout a task has ever run counts equally, so a task the
        policy has just learned keeps its early failures and goes on costing
        unanimous groups before it graduates. At 0.5 each older group counts
        half as much as the one after it, and a task that jumps from 30% to
        all-success clears a 0.9 threshold after four groups instead of lingering. The
        ``min_trials`` guard still counts raw rollouts.
        """

        shuffle: bool = True
        """Shuffle the tasks before filling the pool.

        Off, the pool and its reserve take the taskset's own order, so a list
        ranked by how well each task was screened is drawn best-first.
        """

        seed: int = 42

        @model_validator(mode="after")
        def validate_thresholds(self):
            if self.retire_below >= self.graduate_above:
                raise ValueError("retire_below must be under graduate_above")
            if self.max_trials is not None and self.max_trials < self.min_trials:
                raise ValueError("max_trials must be at least min_trials")
            return self

    return StreamingPoolSamplerConfig


class TaskRecord:
    """One task's accumulated evidence.

    ``successes`` and ``trials`` are the (possibly decayed) evidence the
    posterior reads; ``seen`` is the raw count of rollouts, which is what the
    ``min_trials`` guard is about.
    """

    __slots__ = ("seen", "successes", "trials")

    def __init__(self, successes: float = 0, trials: float = 0, seen: int | None = None):
        self.successes = successes
        self.trials = trials
        self.seen = int(trials) if seen is None else seen

    def observe(self, rewards: Sequence[float], decay: float = 1.0) -> None:
        # Harbor verifiers write a scalar; this recipe's are binary in practice,
        # and a partial-credit verifier should still push a task toward
        # retirement in proportion to how well it is going. Counting the reward
        # mass rather than exact ones does both.
        self.successes = self.successes * decay + round(
            sum(max(0.0, min(1.0, reward)) for reward in rewards)
        )
        self.trials = self.trials * decay + len(rewards)
        self.seen += len(rewards)

    def rate(self, alpha: float, beta: float) -> float:
        return beta_posterior_mean(self.successes, self.trials, alpha=alpha, beta=beta)

    def state(self) -> dict:
        return {"successes": self.successes, "trials": self.trials, "seen": self.seen}


class StreamingPool:
    """Sample a fixed-size active pool; retire and refill as tasks resolve.

    Framework-free, and bound to prime-rl's ``TaskSampler`` by
    :func:`sampler_class`. It lives at module level so that each method is
    measured on its own, the way the sibling harness loops are: a class nested
    inside its factory is scored as the sum of everything in it.
    """

    def __init__(self, config, tasks):
        if not isinstance(tasks, Sequence):
            tasks = list(tasks) if isinstance(tasks, Iterator) else None
        if not tasks:
            raise ValueError("StreamingPool requires a finite, non-empty taskset")
        self.config = config
        self.rng = random.Random(config.seed)
        # The reserve is shuffled once, here, rather than sampled from at
        # random on each refill: a run that is resumed then draws the same
        # replacements in the same order as one that was never interrupted.
        order = list(tasks)
        if config.shuffle:
            self.rng.shuffle(order)
        self.tasks_by_key = {task.key: task for task in order}
        if len(self.tasks_by_key) != len(order):
            raise ValueError("Task keys must be unique within a taskset")
        keys = [task.key for task in order]
        self.active: list[str] = keys[: config.active]
        self.reserve: list[str] = keys[config.active :]
        self.records: dict[str, TaskRecord] = {}
        self.retired: dict[str, str] = {}

    def __next__(self):
        if not self.active:
            raise RuntimeError("StreamingPool exhausted every task in its reserve")
        return self.tasks_by_key[self.rng.choice(self.active)]

    def score(self, trace) -> float:
        if self.config.score_by == "reward":
            return trace.reward
        solved = trace.rewards.get("solved")
        return 0.0 if solved is None else solved.value

    def observe(self, group) -> None:
        rewards = [
            self.score(trace)
            for episode in group
            for trace in episode.traces
            if not trace.has_error and trace.agent.trainable
        ]
        if not rewards:
            return
        key = group[0].task.key
        if key is None:
            raise ValueError("A finalized group is missing Task.key")
        record = self.records.setdefault(key, TaskRecord())
        record.observe(rewards, self.config.decay)
        self.retire_if_resolved(key, record)

    def resolution(self, record: TaskRecord) -> str | None:
        """Why this task should leave the pool, or ``None`` to keep it."""
        if record.seen < self.config.min_trials:
            return None
        rate = record.rate(self.config.alpha, self.config.beta)
        if rate > self.config.graduate_above:
            return GRADUATED
        if rate < self.config.retire_below:
            return EXHAUSTED
        if self.config.max_trials is not None and record.seen >= self.config.max_trials:
            return CAPPED
        return None

    def retire_if_resolved(self, key: str, record: TaskRecord) -> None:
        if key not in self.active:
            return
        # Retirement requires a replacement. Without this the pool is a one-way
        # valve: every task eventually resolves, so `active` shrinks to nothing
        # and `__next__` raises inside the orchestrator's task selection, taking
        # the run down. At the configured thresholds that is not a tail case --
        # an all-failure task resolves after three groups and an all-success one
        # after two, so a 256-task reserve drains in ~768 groups against a
        # ~800-group budget. Once the reserve is empty the pool stops being a
        # curriculum and simply keeps serving what it has, which is the right
        # degradation: sampling a saturated task wastes a batch, but ending the
        # run wastes the night.
        if not self.reserve:
            return
        reason = self.resolution(record)
        if reason is None:
            return
        self.active.remove(key)
        self.retired[key] = reason
        # A retired task is never recycled: the evidence that retired it is
        # exactly the evidence that it has nothing left to teach, and one that
        # re-entered would be retired again on its next two groups, having spent
        # a batch of episodes to prove it twice.
        self.active.append(self.reserve.pop(0))

    def state_dict(self) -> dict[str, Any]:
        return {
            "rng": self.rng.getstate(),
            "active": list(self.active),
            "reserve": list(self.reserve),
            "retired": dict(self.retired),
            "records": {key: record.state() for key, record in self.records.items()},
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.check_keys(state_dict)
        self.rng.setstate(state_dict["rng"])
        self.active = list(state_dict["active"])
        self.reserve = list(state_dict["reserve"])
        self.retired = dict(state_dict["retired"])
        self.records = {key: TaskRecord(**value) for key, value in state_dict["records"].items()}
        # Tasks added to the list since the checkpoint join the end of the reserve, in list
        # order, so a run whose reserve is running dry can be resumed with more tasks.
        saved = {*self.active, *self.reserve, *self.retired}
        self.reserve += [key for key in self.tasks_by_key if key not in saved]

    def check_keys(self, state_dict: dict[str, Any]) -> None:
        """Refuse a checkpoint whose tasks this taskset does not hold.

        Without this, the first draw fails with a bare ``KeyError`` that the
        orchestrator reports from inside its cleanup.
        """
        saved = {*state_dict["active"], *state_dict["reserve"], *state_dict["retired"]}
        missing = sorted(saved - self.tasks_by_key.keys())
        if missing:
            raise ValueError(
                f"{len(missing)} of {len(saved)} tasks in the checkpointed pool are not in "
                f"this taskset, for example {missing[:3]}; the checkpoint was keyed differently"
            )

    def active_rates(self) -> list[float]:
        return [
            record.rate(self.config.alpha, self.config.beta)
            for key, record in self.records.items()
            if key in self.active
        ]

    def metrics(self) -> dict[str, float]:
        reasons = list(self.retired.values())
        rates = self.active_rates()
        return {
            "pool/active": float(len(self.active)),
            "pool/reserve": float(len(self.reserve)),
            # The headline progress metric: monotone, and only moved by the
            # policy learning to solve something it previously could not.
            "pool/graduated": float(reasons.count(GRADUATED)),
            "pool/exhausted": float(reasons.count(EXHAUSTED)),
            "pool/capped": float(reasons.count(CAPPED)),
            "pool/scored_active": float(len(rates)),
            "pool/mean_active_rate": (sum(rates) / len(rates)) if rates else 0.0,
        }


@lru_cache(maxsize=1)
def sampler_class():
    """Bind :class:`StreamingPool` to prime-rl's sampler interface.

    Cached for the same reason as :func:`config_class`. ``StreamingPool`` comes
    first among the bases so that its concrete methods win over
    ``TaskSampler``'s no-op defaults.
    """
    from prime_rl.orchestrator.curriculum.samplers.base import TaskSampler

    class StreamingPoolSampler(StreamingPool, TaskSampler):
        pass

    return StreamingPoolSampler


def register() -> type:
    """Teach prime-rl's curriculum about this sampler, and return the class.

    Prime-RL picks a sampler by matching a Pydantic discriminated union on a
    ``type`` field and then mapping config class to sampler class in a chain of
    ``isinstance`` checks. Both are closed, exactly as the verifiers runtime
    union is, so this is the same outside-in registration that
    :func:`terminal_agents_rl.verifiers_runtime.register` performs -- and it has
    the same trap. ``CurriculumConfig`` annotates its ``sampler`` field with the
    union *by value*, so the field's schema is fixed the moment that module is
    imported. Rebinding the union afterwards leaves the field validating against
    the original two tags and rejecting ours as an unknown discriminator, which
    does not fail until a config naming it is parsed. So the field is repointed
    and every model that carries it rebuilt.

    Idempotent, because rollout workers import this more than once.
    """
    from typing import Annotated, Union

    from prime_rl.configs import orchestrator as orch
    from prime_rl.orchestrator.curriculum import base as curriculum_base

    config_cls = config_class()
    sampler_cls = sampler_class()
    if getattr(orch, "_terminal_agents_rl_registered", False):
        return sampler_cls

    widened = Annotated[
        Union[orch.TaskSamplerConfig.__origin__, config_cls],  # noqa: UP007 -- Annotated needs it
        Field(discriminator="type"),
    ]
    orch.StreamingPoolSamplerConfig = config_cls
    orch.TaskSamplerConfig = widened
    _repoint(orch, widened)

    original = curriculum_base.Curriculum.__init__

    def __init__(self, config, tasks):
        if config is not None and isinstance(config.sampler, config_cls):
            self.sampler = sampler_cls(config.sampler, tasks)
            self.gates = _gates(config)
            return
        original(self, config, tasks)

    curriculum_base.Curriculum.__init__ = __init__
    orch._terminal_agents_rl_registered = True
    return sampler_cls


def _repoint(orch, widened) -> None:
    """Point every field annotated with the sampler union at the widened one."""
    import sys

    from pydantic import BaseModel

    orch.CurriculumConfig.model_fields["sampler"].annotation = widened
    orch.CurriculumConfig.model_rebuild(force=True)
    # The curriculum is reached through the train source, and a parent model
    # caches its child's schema, so rebuilding the leaf alone is not enough.
    for model in (orch.TrainSourceConfig, orch.TrainConfig, orch.OrchestratorConfig):
        model.model_rebuild(force=True)
    # Any other loaded model that embeds one of those caches it too, and naming
    # them individually is what leaves a hidden ordering dependency: `RLConfig`
    # contains `OrchestratorConfig`, so registering after `prime_rl.configs.rl`
    # is imported would otherwise leave the run rejecting our own tag. Today
    # that import happens later, but "today" is not a contract. Sweep instead,
    # as `verifiers_runtime._widen_config_fields` does for the runtime union.
    for module in list(sys.modules.values()):
        for attribute in list(vars(module).values()) if module else ():
            if isinstance(attribute, type) and issubclass(attribute, BaseModel):
                _rebuild_if_affected(attribute, orch)


def _rebuild_if_affected(model, orch) -> None:
    """Rebuild *model* when it embeds a config whose schema just changed."""
    affected = (orch.CurriculumConfig, orch.TrainSourceConfig, orch.TrainConfig)
    try:
        fields = model.model_fields
    except Exception:  # noqa: BLE001 -- a half-built model is not ours to fix
        return
    for field in fields.values():
        annotation = repr(field.annotation)
        if any(cls.__name__ in annotation for cls in (*affected, orch.OrchestratorConfig)):
            with contextlib.suppress(Exception):
                model.model_rebuild(force=True)
            return


def _gates(config) -> dict:
    """The gate construction the patched-out branch of ``Curriculum`` performs."""
    from prime_rl.configs.orchestrator import AdvRangeGateConfig
    from prime_rl.orchestrator.curriculum.gates import AdvRangeGate

    gates = {}
    for name, gate_config in config.gates.items():
        if not isinstance(gate_config, AdvRangeGateConfig):
            raise TypeError(f"Unsupported admission gate config: {type(gate_config).__name__}")
        gates[name] = AdvRangeGate(gate_config)
    return gates
