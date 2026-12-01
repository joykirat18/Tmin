"""A small active pool, refilled from a reserve as the policy resolves tasks."""

from types import SimpleNamespace

import pytest

from terminal_agents_rl.task_priority import beta_posterior_mean

pytest.importorskip("prime_rl")

from terminal_agents_rl import curriculum_pool  # noqa: E402


@pytest.fixture(scope="module")
def sampler_cls():
    return curriculum_pool.register()


@pytest.fixture(scope="module")
def config_cls():
    return curriculum_pool.config_class()


def task(key):
    return SimpleNamespace(key=key)


def group(task_key, rewards):
    """A finalized group, shaped as the sampler reads one."""
    traces = [
        SimpleNamespace(reward=reward, has_error=False, agent=SimpleNamespace(trainable=True))
        for reward in rewards
    ]
    return [SimpleNamespace(task=task(task_key), traces=traces)]


def build(sampler_cls, config_cls, count=10, **overrides):
    config = config_cls(active=overrides.pop("active", 3), seed=7, **overrides)
    return sampler_cls(config, [task(f"t{i}") for i in range(count)])


def describe_the_posterior_estimate():
    def it_returns_the_prior_mean_before_any_evidence():
        assert beta_posterior_mean(0, 0) == pytest.approx(0.5)

    def it_moves_in_proportion_to_evidence_rather_than_to_the_last_group():
        # One all-success group of eight. The empirical rate says 1.0; the
        # posterior says something a second group can still move.
        assert beta_posterior_mean(8, 8) == pytest.approx(9 / 10)
        assert beta_posterior_mean(80, 80) > beta_posterior_mean(8, 8)

    def it_never_reaches_certainty_from_a_finite_sample():
        assert beta_posterior_mean(1000, 1000) < 1.0
        assert beta_posterior_mean(0, 1000) > 0.0


def describe_the_active_pool(sampler_cls, config_cls):
    def it_samples_only_from_the_active_pool(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, active=3)
        assert len(sampler.active) == 3
        assert len(sampler.reserve) == 7
        drawn = {next(sampler).key for _ in range(200)}
        assert drawn == set(sampler.active)

    def it_retires_a_mastered_task_and_pulls_in_a_replacement(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, active=3, min_trials=8)
        graduating = sampler.active[0]
        replacement_pending = sampler.reserve[0]
        for _ in range(4):
            sampler.observe(group(graduating, [1.0] * 8))
        assert graduating not in sampler.active
        assert sampler.retired[graduating] == curriculum_pool.GRADUATED
        assert replacement_pending in sampler.active
        assert len(sampler.active) == 3

    def it_retires_a_task_the_policy_cannot_touch(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, active=3, min_trials=8)
        dead = sampler.active[0]
        for _ in range(8):
            sampler.observe(group(dead, [0.0] * 8))
        assert dead not in sampler.active
        assert sampler.retired[dead] == curriculum_pool.EXHAUSTED

    def it_keeps_a_task_that_is_still_teaching_something(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, active=3, min_trials=8)
        middling = sampler.active[0]
        for _ in range(6):
            sampler.observe(group(middling, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
        assert middling in sampler.active
        assert middling not in sampler.retired

    def it_will_not_retire_a_task_on_a_single_lucky_group(sampler_cls, config_cls):
        # The whole point of the posterior: one all-success group of eight is
        # not evidence of mastery, and prime-rl's own sampler would act on it.
        sampler = build(sampler_cls, config_cls, active=3, min_trials=16)
        lucky = sampler.active[0]
        sampler.observe(group(lucky, [1.0] * 8))
        assert lucky in sampler.active

    def it_never_recycles_a_retired_task(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, active=2, count=3, min_trials=8)
        first = sampler.active[0]
        for _ in range(4):
            sampler.observe(group(first, [1.0] * 8))
        assert first not in sampler.active
        assert first not in sampler.reserve

    def it_keeps_serving_tasks_once_the_reserve_runs_dry(sampler_cls, config_cls):
        """The pool must never become a one-way valve.

        Every task resolves eventually, so a sampler that retires without
        replacing shrinks to nothing and then raises inside the orchestrator's
        task selection, killing the run. At the shipped thresholds that is the
        expected case rather than a tail one, so this drives the pool well past
        exhaustion and asserts it keeps serving.
        """
        sampler = build(sampler_cls, config_cls, active=4, count=12, min_trials=8)
        for _ in range(200):
            for key in list(sampler.active):
                # All-success and all-failure both resolve a task; alternate so
                # neither retirement reason is the only one exercised.
                rewards = [1.0] * 8 if len(sampler.retired) % 2 else [0.0] * 8
                sampler.observe(group(key, rewards))
        assert sampler.reserve == []
        assert len(sampler.active) == 4, "active pool drained below its configured size"
        assert next(sampler) is not None

    def it_stops_retiring_rather_than_emptying_the_active_pool(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, active=2, count=3, min_trials=8)
        for _ in range(50):
            for key in list(sampler.active):
                sampler.observe(group(key, [1.0] * 8))
        # One replacement was available, so exactly one task could retire.
        assert len(sampler.retired) == 1
        assert len(sampler.active) == 2
        assert sampler.reserve == []

    def it_ignores_a_group_whose_rollouts_all_errored(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, active=3)
        key = sampler.active[0]
        errored = [
            SimpleNamespace(reward=1.0, has_error=True, agent=SimpleNamespace(trainable=True))
        ]
        sampler.observe([SimpleNamespace(task=task(key), traces=errored)])
        assert key not in sampler.records


def describe_recent_weighted_evidence(sampler_cls, config_cls):
    def it_graduates_a_task_the_policy_just_learned(sampler_cls, config_cls):
        """A lifetime average keeps early failures; a decayed one lets them go."""

        def learned(decay):
            sampler = build(
                sampler_cls, config_cls, active=3, min_trials=32, decay=decay, graduate_above=0.9
            )
            key = sampler.active[0]
            for _ in range(3):
                sampler.observe(group(key, [1.0] * 5 + [0.0] * 11))
            for _ in range(4):
                sampler.observe(group(key, [1.0] * 16))
            return sampler.retired.get(key)

        assert learned(decay=1.0) is None
        assert learned(decay=0.5) == curriculum_pool.GRADUATED

    def it_does_not_graduate_on_one_lucky_group(sampler_cls, config_cls):
        sampler = build(
            sampler_cls, config_cls, active=3, min_trials=32, decay=0.5, graduate_above=0.9
        )
        key = sampler.active[0]
        for _ in range(4):
            sampler.observe(group(key, [1.0] * 8 + [0.0] * 8))
        sampler.observe(group(key, [1.0] * 16))
        assert key in sampler.active

    def it_counts_raw_rollouts_toward_the_minimum_before_retiring(sampler_cls, config_cls):
        # Decayed evidence never sums past 32 trials at groups of 16; the guard
        # must still open once 48 rollouts have actually run.
        sampler = build(
            sampler_cls, config_cls, active=3, min_trials=48, decay=0.5, retire_below=0.05
        )
        key = sampler.active[0]
        for _ in range(3):
            sampler.observe(group(key, [0.0] * 16))
        assert sampler.retired.get(key) == curriculum_pool.EXHAUSTED

    def it_resumes_with_the_decayed_evidence_intact(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, active=3, min_trials=64, decay=0.5)
        key = sampler.active[0]
        for rewards in ([1.0] * 4 + [0.0] * 12, [1.0] * 12 + [0.0] * 4):
            sampler.observe(group(key, rewards))
        restored = build(sampler_cls, config_cls, active=3, min_trials=64, decay=0.5)
        restored.load_state_dict(sampler.state_dict())
        assert restored.records[key].rate(1.0, 1.0) == sampler.records[key].rate(1.0, 1.0)
        assert restored.records[key].seen == 32


def describe_a_rollout_cap(sampler_cls, config_cls):
    def it_retires_a_task_that_plateaus_below_graduation(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, active=3, min_trials=32, max_trials=96, decay=0.5)
        key = sampler.active[0]
        for _ in range(5):
            sampler.observe(group(key, [1.0] * 13 + [0.0] * 3))
        assert key in sampler.active
        sampler.observe(group(key, [1.0] * 13 + [0.0] * 3))
        assert sampler.retired[key] == curriculum_pool.CAPPED

    def it_names_graduation_rather_than_the_cap_when_both_apply(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, active=3, min_trials=32, max_trials=32, decay=0.5)
        key = sampler.active[0]
        for _ in range(2):
            sampler.observe(group(key, [1.0] * 16))
        assert sampler.retired[key] == curriculum_pool.GRADUATED

    def it_counts_rollouts_from_before_a_resume(sampler_cls, config_cls):
        """A run resumed with a cap applies it to what the checkpoint already saw."""
        uncapped = build(sampler_cls, config_cls, active=3, min_trials=32, decay=0.5)
        key = uncapped.active[0]
        for _ in range(8):
            uncapped.observe(group(key, [1.0] * 12 + [0.0] * 4))
        assert key in uncapped.active

        capped = build(sampler_cls, config_cls, active=3, min_trials=32, max_trials=96, decay=0.5)
        capped.load_state_dict(uncapped.state_dict())
        capped.observe(group(key, [1.0] * 12 + [0.0] * 4))
        assert capped.retired[key] == curriculum_pool.CAPPED
        assert capped.metrics()["pool/capped"] == 1.0

    def it_rejects_a_cap_below_the_minimum(config_cls):
        with pytest.raises(ValueError, match="max_trials"):
            config_cls(min_trials=32, max_trials=16)


def describe_a_ranked_task_list(sampler_cls, config_cls):
    def it_fills_the_pool_and_reserve_in_the_order_given_when_unshuffled(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, active=3, count=6, shuffle=False)
        assert sampler.active == ["t0", "t1", "t2"]
        assert sampler.reserve == ["t3", "t4", "t5"]

    def it_replaces_a_retired_task_with_the_next_one_in_rank(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, active=3, count=6, shuffle=False, min_trials=8)
        for _ in range(4):
            sampler.observe(group("t1", [1.0] * 8))
        assert sampler.active == ["t0", "t2", "t3"]


def judged_group(task_key, outcomes):
    """A finalized group whose trainer reward is a rubric judge's: 0.8 a pass, 0.15 a fail."""
    traces = [
        SimpleNamespace(
            reward=0.8 if solved else 0.15,
            rewards={"solved": SimpleNamespace(value=1.0 if solved else 0.0)},
            has_error=False,
            agent=SimpleNamespace(trainable=True),
        )
        for solved in outcomes
    ]
    return [SimpleNamespace(task=task(task_key), traces=traces)]


def describe_scoring_by_the_verifier(sampler_cls, config_cls):
    def it_graduates_a_task_always_passed_under_a_judged_reward(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, min_trials=16, score_by="solved")
        key = sampler.active[0]
        for _ in range(3):
            sampler.observe(judged_group(key, [True] * 16))
        assert sampler.retired == {key: curriculum_pool.GRADUATED}

    def it_retires_a_task_always_failed_under_a_judged_reward(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, min_trials=16, score_by="solved")
        key = sampler.active[0]
        for _ in range(3):
            sampler.observe(judged_group(key, [False] * 16))
        assert sampler.retired == {key: curriculum_pool.EXHAUSTED}

    def it_keeps_both_in_the_pool_when_scoring_by_the_reward(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, min_trials=16)
        passed, failed = sampler.active[0], sampler.active[1]
        for _ in range(3):
            sampler.observe(judged_group(passed, [True] * 16))
            sampler.observe(judged_group(failed, [False] * 16))
        assert sampler.retired == {}


def describe_the_progress_metrics(sampler_cls, config_cls):
    def it_counts_graduations_separately_from_exhaustions(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, active=4, count=12, min_trials=8)
        solved, dead = sampler.active[0], sampler.active[1]
        for _ in range(4):
            sampler.observe(group(solved, [1.0] * 8))
        for _ in range(8):
            sampler.observe(group(dead, [0.0] * 8))
        metrics = sampler.metrics()
        assert metrics["pool/graduated"] == 1.0
        assert metrics["pool/exhausted"] == 1.0
        assert metrics["pool/active"] == 4.0
        assert metrics["pool/reserve"] == 6.0

    def it_reports_the_mean_posterior_of_the_tasks_being_trained_on(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, active=3, min_trials=64)
        for key in sampler.active:
            sampler.observe(group(key, [1.0, 0.0]))
        assert sampler.metrics()["pool/scored_active"] == 3.0
        assert sampler.metrics()["pool/mean_active_rate"] == pytest.approx(0.5)


def describe_resumption(sampler_cls, config_cls):
    def it_restores_the_pool_the_evidence_and_the_draw_order(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, active=3, min_trials=8)
        retiring = sampler.active[0]
        for _ in range(4):
            sampler.observe(group(retiring, [1.0] * 8))
        for _ in range(5):
            sampler.observe(group(sampler.active[0], [1.0, 0.0]))
        state = sampler.state_dict()
        expected = [next(sampler).key for _ in range(20)]

        restored = build(sampler_cls, config_cls, active=3, min_trials=8)
        restored.load_state_dict(state)
        assert restored.active == sampler.active
        assert restored.reserve == sampler.reserve
        assert restored.retired == sampler.retired
        assert [next(restored).key for _ in range(20)] == expected
        key = sampler.active[0]
        assert restored.records[key].trials == sampler.records[key].trials

    def it_appends_tasks_added_since_the_checkpoint_to_the_reserve(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, count=5, active=3, shuffle=False)
        state = sampler.state_dict()
        restored = build(sampler_cls, config_cls, count=8, active=3, shuffle=False)
        restored.load_state_dict(state)
        assert restored.active == sampler.active
        assert restored.reserve == [*sampler.reserve, "t5", "t6", "t7"]

    def it_draws_an_added_task_only_after_the_saved_reserve(sampler_cls, config_cls):
        sampler = build(sampler_cls, config_cls, count=4, active=3, shuffle=False, min_trials=8)
        restored = build(sampler_cls, config_cls, count=5, active=3, shuffle=False, min_trials=8)
        restored.load_state_dict(sampler.state_dict())
        for _ in range(2):
            for key in list(restored.active):
                restored.observe(group(key, [1.0] * 8))
        assert restored.retired.keys() >= {"t0", "t1"}
        assert restored.active[-2:] == ["t3", "t4"]

    def it_refuses_a_checkpoint_keyed_by_tasks_this_taskset_does_not_hold(sampler_cls, config_cls):
        state = build(sampler_cls, config_cls, active=3).state_dict()
        state["active"] = ["stale-hash", *state["active"][1:]]
        restored = build(sampler_cls, config_cls, active=3)
        with pytest.raises(ValueError, match="stale-hash"):
            restored.load_state_dict(state)


def describe_registration(sampler_cls, config_cls):
    def it_rejects_a_taskset_it_cannot_enumerate(sampler_cls, config_cls):
        with pytest.raises(ValueError, match="finite"):
            sampler_cls(config_cls(active=2), iter([]))

    def it_rejects_duplicate_task_keys(sampler_cls, config_cls):
        with pytest.raises(ValueError, match="unique"):
            sampler_cls(config_cls(active=2), [task("same"), task("same")])

    def it_rejects_thresholds_that_cross(config_cls):
        with pytest.raises(ValueError, match="retire_below"):
            config_cls(graduate_above=0.2, retire_below=0.5)

    def it_builds_our_sampler_through_prime_rls_own_curriculum(sampler_cls, config_cls):
        from prime_rl.configs.orchestrator import CurriculumConfig
        from prime_rl.orchestrator.curriculum import Curriculum

        config = CurriculumConfig.model_validate(
            {"sampler": {"type": "streaming_pool", "active": 2}}
        )
        curriculum = Curriculum(config, [task(f"t{i}") for i in range(5)])
        assert isinstance(curriculum.sampler, sampler_cls)
        assert len(curriculum.sampler.active) == 2

    def it_leaves_prime_rls_own_samplers_reachable(sampler_cls):
        from prime_rl.configs.orchestrator import CurriculumConfig
        from prime_rl.orchestrator.curriculum import Curriculum, DifficultyPoolSampler

        config = CurriculumConfig.model_validate({"sampler": {"type": "difficulty_pool"}})
        curriculum = Curriculum(config, [task(f"t{i}") for i in range(5)])
        assert isinstance(curriculum.sampler, DifficultyPoolSampler)

    def it_still_builds_the_admission_gates_alongside_our_sampler(sampler_cls):
        from prime_rl.configs.orchestrator import CurriculumConfig
        from prime_rl.orchestrator.curriculum import Curriculum

        config = CurriculumConfig.model_validate(
            {
                "sampler": {"type": "streaming_pool", "active": 2},
                "gates": {"advantage": {"type": "advantage_range"}},
            }
        )
        curriculum = Curriculum(config, [task(f"t{i}") for i in range(5)])
        assert set(curriculum.gates) == {"advantage"}


def describe_the_shipped_configs(sampler_cls):
    """The call site: a whole RL config, parsed the way a run parses one.

    Building ``CurriculumConfig`` directly does not exercise the nested
    ``TrainSourceConfig -> TrainConfig -> OrchestratorConfig -> RLConfig``
    chain that ``_repoint`` exists to fix, so dropping a model from that sweep
    passes every other test in this file while breaking every real run.
    """

    import tomllib
    from pathlib import Path

    import pytest as _pytest

    CONFIGS = sorted(Path("experiments/unhardened_verifier_stage1").glob("*.toml")) + sorted(
        Path("experiments/unhardened_verifier").glob("*.toml")
    )

    @_pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
    def it_parses_through_the_full_rl_config(sampler_cls, path):
        from prime_rl.configs.rl import RLConfig

        config = RLConfig.model_validate(tomllib.loads(path.read_text()))
        for source in config.orchestrator.train.source:
            assert isinstance(source.curriculum.sampler, curriculum_pool.config_class())

    def it_trains_every_parameter_rather_than_an_adapter():
        from prime_rl.configs.rl import RLConfig

        config = RLConfig.model_validate(
            tomllib.loads(Path("experiments/unhardened_verifier/rl.toml").read_text())
        )
        # The run is meant to be a full finetune; a stray lora block would make
        # it quietly something else, at a learning rate chosen for full tuning.
        assert config.trainer.model.lora is None
        assert config.trainer.optim.lr == 1e-6
