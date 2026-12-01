"""DPPO's trust region: which tokens keep their gradient, and which do not."""

import math

import torch

from terminal_agents_rl import dppo, trust_region


def _logprob(probability: float) -> float:
    return math.log(probability)


def describe_measuring_divergence_between_the_sampler_and_the_policy():
    def it_reports_total_variation_as_the_gap_between_the_two_probabilities():
        behavior = torch.tensor([[_logprob(0.5)]])
        policy = torch.tensor([[_logprob(0.2)]])
        divergence = trust_region.binary_divergence(
            behavior, policy, trust_region.Divergence.TOTAL_VARIATION
        )
        assert divergence.item() == pytest_approx(0.3)

    def it_reports_zero_when_the_policy_still_matches_the_sampler():
        same = torch.tensor([[_logprob(0.4)]])
        assert trust_region.binary_divergence(same, same, "tv").item() == pytest_approx(0.0)
        assert trust_region.binary_divergence(same, same, "kl").item() == pytest_approx(0.0)

    def it_supports_kl_as_well_and_grows_with_the_gap():
        behavior = torch.tensor([[_logprob(0.5)]])
        near = trust_region.binary_divergence(behavior, torch.tensor([[_logprob(0.45)]]), "kl")
        far = trust_region.binary_divergence(behavior, torch.tensor([[_logprob(0.1)]]), "kl")
        assert far.item() > near.item() > 0


def _mask_for(
    behavior_p: float, policy_p: float, advantage: float, threshold: float = 0.1
) -> float:
    behavior = torch.tensor([[_logprob(behavior_p)]])
    policy = torch.tensor([[_logprob(policy_p)]])
    return trust_region.trust_region_mask(
        policy_logprobs=policy,
        behavior_logprobs=behavior,
        advantages=torch.tensor([[advantage]]),
        ratio=torch.exp(policy - behavior),
        response_mask=torch.ones(1, 1),
        kind="tv",
        threshold=threshold,
    ).item()


def describe_the_trust_region_mask():
    def it_keeps_a_token_that_has_barely_moved_whatever_the_advantage():
        assert _mask_for(behavior_p=0.50, policy_p=0.52, advantage=+1.0) == 1.0
        assert _mask_for(behavior_p=0.50, policy_p=0.48, advantage=-1.0) == 1.0

    def it_blocks_raising_a_token_that_is_already_far_too_likely():
        assert _mask_for(behavior_p=0.20, policy_p=0.60, advantage=+1.0) == 0.0

    def it_blocks_suppressing_a_token_that_is_already_far_too_unlikely():
        assert _mask_for(behavior_p=0.60, policy_p=0.20, advantage=-1.0) == 0.0

    def it_still_allows_an_update_that_pulls_back_towards_the_sampler():
        # Far outside the region, but a negative advantage on an over-likely token
        # lowers the ratio -- exactly the correction the trust region wants.
        assert _mask_for(behavior_p=0.20, policy_p=0.60, advantage=-1.0) == 1.0
        assert _mask_for(behavior_p=0.60, policy_p=0.20, advantage=+1.0) == 1.0

    def it_widens_as_the_threshold_grows():
        assert _mask_for(behavior_p=0.20, policy_p=0.60, advantage=+1.0, threshold=0.5) == 1.0

    def it_never_keeps_a_token_outside_the_response():
        mask = trust_region.trust_region_mask(
            policy_logprobs=torch.zeros(1, 3),
            behavior_logprobs=torch.zeros(1, 3),
            advantages=torch.ones(1, 3),
            ratio=torch.ones(1, 3),
            response_mask=torch.tensor([[1.0, 1.0, 0.0]]),
            kind="tv",
            threshold=0.1,
        )
        assert mask.tolist() == [[1.0, 1.0, 0.0]]


def describe_configuring_dppo():
    def it_turns_off_trls_own_vllm_correction_because_dppo_replaces_it():
        config = dppo.DPPOConfig(output_dir="/tmp/x", use_vllm=True)
        assert config.vllm_importance_sampling_correction is False

    def it_refuses_a_threshold_that_would_mask_nothing_or_everything():
        import pytest

        with pytest.raises(ValueError, match="divergence_threshold"):
            dppo.DPPOConfig(output_dir="/tmp/x", use_vllm=True, divergence_threshold=0.0)

    def it_refuses_to_run_without_vllm_because_it_has_no_sampler_to_compare_against():
        import pytest

        with pytest.raises(ValueError, match="requires vLLM"):
            dppo.DPPOConfig(output_dir="/tmp/x", use_vllm=False)


def pytest_approx(value: float):
    from pytest import approx

    return approx(value, abs=1e-6)


def describe_options_dppo_does_not_implement():
    def it_refuses_an_entropy_bonus_rather_than_quietly_ignoring_it():
        import pytest

        with pytest.raises(ValueError, match="entropy_coef"):
            dppo.DPPOConfig(output_dir="/tmp/x", use_vllm=True, entropy_coef=0.01)

    def it_refuses_the_high_entropy_token_filter_for_the_same_reason():
        import pytest

        with pytest.raises(ValueError, match="top_entropy_quantile"):
            dppo.DPPOConfig(output_dir="/tmp/x", use_vllm=True, top_entropy_quantile=0.2)

    def it_accepts_a_configuration_that_leaves_them_alone():
        assert dppo.DPPOConfig(output_dir="/tmp/x", use_vllm=True).entropy_coef == 0.0
