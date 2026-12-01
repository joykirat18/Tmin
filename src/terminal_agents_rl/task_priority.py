"""Probability utilities for choosing informative RL task groups."""

from __future__ import annotations

from math import comb, exp, lgamma


def dead_group_probability(success_probability: float, group_size: int) -> float:
    """Return the probability that every binary reward in a group agrees."""
    _validate_probability(success_probability)
    _validate_group_size(group_size)
    return success_probability**group_size + (1.0 - success_probability) ** group_size


def unbiased_dead_group_rate(successes: int, trials: int, group_size: int) -> float:
    """Estimate group unanimity without plugging in a noisy empirical rate.

    This is the finite-population U-statistic: among every size-``group_size``
    subset of the observed rollouts, count the subsets that are all successes
    or all failures. It is unbiased for ``p**g + (1-p)**g`` when the rollouts
    are exchangeable Bernoulli draws.
    """
    _validate_counts(successes, trials)
    _validate_group_size(group_size)
    if trials < group_size:
        raise ValueError("trials must be at least group_size")
    failures = trials - successes
    return (comb(successes, group_size) + comb(failures, group_size)) / comb(trials, group_size)


def beta_posterior_dead_group_rate(
    successes: int,
    trials: int,
    group_size: int,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> float:
    """Return posterior expected unanimity under a Beta-Binomial model."""
    _validate_counts(successes, trials)
    _validate_group_size(group_size)
    if alpha <= 0 or beta <= 0:
        raise ValueError("alpha and beta must be positive")
    posterior_alpha = alpha + successes
    posterior_beta = beta + trials - successes
    return _beta_ratio(
        posterior_alpha + group_size, posterior_beta, posterior_alpha, posterior_beta
    ) + _beta_ratio(posterior_alpha, posterior_beta + group_size, posterior_alpha, posterior_beta)


def beta_posterior_mean(
    successes: int,
    trials: int,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> float:
    """Return the posterior mean success rate under a Beta-Binomial model.

    The smoothed alternative to ``successes / trials`` for deciding what a task
    is worth sampling. It is defined at zero trials, where it returns the
    prior's mean rather than dividing by zero, and it moves in proportion to
    evidence -- which an empirical rate over one group of eight does not.
    """
    _validate_counts(successes, trials)
    if alpha <= 0 or beta <= 0:
        raise ValueError("alpha and beta must be positive")
    return (alpha + successes) / (alpha + beta + trials)


def _beta_ratio(a: float, b: float, denominator_a: float, denominator_b: float) -> float:
    return exp(_log_beta(a, b) - _log_beta(denominator_a, denominator_b))


def _log_beta(a: float, b: float) -> float:
    return lgamma(a) + lgamma(b) - lgamma(a + b)


def _validate_probability(value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError("success_probability must be between zero and one")


def _validate_group_size(group_size: int) -> None:
    if group_size < 1:
        raise ValueError("group_size must be positive")


def _validate_counts(successes: int, trials: int) -> None:
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("counts must satisfy 0 <= successes <= trials")
