"""Filling in the positions where the rollout policy has nothing to say."""

import math

import torch

from terminal_agents_rl.trust_region import as_behavior_policy


def _ratio(reported, policy, mask):
    behavior = as_behavior_policy(
        torch.tensor([reported]), torch.tensor([policy]), torch.tensor([mask], dtype=torch.float)
    )
    return torch.exp(torch.tensor([policy]) - behavior)


def describe_reconciling_the_sampler_with_the_policy():
    def it_keeps_a_log_probability_the_sampler_actually_reported():
        assert _ratio([math.log(0.25)], [math.log(0.5)], [1.0]).item() == 2.0

    def it_treats_a_token_the_sampler_could_not_score_as_exactly_on_policy():
        # NaN would otherwise propagate; zero would claim the sampler was certain.
        assert _ratio([float("nan")], [math.log(0.5)], [1.0]).item() == 1.0

    def it_treats_padding_outside_the_response_as_exactly_on_policy():
        assert _ratio([math.log(0.25)], [math.log(0.5)], [0.0]).item() == 1.0

    def it_never_leaves_a_nan_for_the_loss_to_propagate():
        behavior = as_behavior_policy(
            torch.tensor([[float("nan"), math.log(0.5), float("nan")]]),
            torch.tensor([[math.log(0.2), math.log(0.3), math.log(0.4)]]),
            torch.tensor([[1.0, 1.0, 0.0]]),
        )
        assert not torch.isnan(behavior).any()
