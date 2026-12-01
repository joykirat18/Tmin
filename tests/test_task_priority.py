"""The task-priority score used to choose informative rollout groups."""

import pytest

from terminal_agents_rl.task_priority import (
    beta_posterior_dead_group_rate,
    dead_group_probability,
    unbiased_dead_group_rate,
)


def describe_dead_group_probability():
    def it_is_smallest_for_a_fifty_fifty_task():
        assert dead_group_probability(0.5, 8) == pytest.approx(2 / 256)

    def it_treats_almost_always_solved_and_almost_never_solved_symmetrically():
        assert dead_group_probability(0.125, 8) == pytest.approx(dead_group_probability(0.875, 8))


def describe_the_unbiased_observed_rate():
    def it_counts_every_observed_size_eight_subgroup_that_is_unanimous():
        assert unbiased_dead_group_rate(8, 16, 8) == pytest.approx(2 / comb_16_8())

    def it_requires_enough_rollouts_to_observe_a_group():
        with pytest.raises(ValueError, match="at least group_size"):
            unbiased_dead_group_rate(3, 7, 8)


def describe_the_smoothed_rate():
    def it_does_not_call_one_observed_failure_a_certainly_dead_group():
        rate = beta_posterior_dead_group_rate(0, 1, 8)
        assert 0.0 < rate < 1.0


def comb_16_8() -> int:
    return 12_870
