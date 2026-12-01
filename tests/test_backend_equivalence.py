"""The two backends must compute the same loss.

The recipe is meant to be portable: a run on TRL and a run on prime-rl should
differ in how they shard and schedule work, never in what they optimise. Both
bindings import the same trust region, and these check that the surrounding
arithmetic agrees too -- because a silent divergence here would look like a
framework effect and get attributed to the wrong thing for weeks.
"""

import importlib
import math

import pytest
import torch

from terminal_agents_rl.dppo import DPPOTrainer
from terminal_agents_rl.prime_rl_loss import DPPOLossConfig, dppo_loss

THRESHOLD = 0.1


class _TrlStub(DPPOTrainer):
    """The TRL binding's `_compute_loss` with everything around it replaced."""

    def __init__(self, policy_logprobs, threshold=THRESHOLD):
        self._policy = policy_logprobs
        self.args = type("Args", (), {"divergence": "tv", "divergence_threshold": threshold})()
        self._metrics = {"train": {}, "eval": {}}
        self.model = type("Model", (), {"training": True})()

    def _policy_logprobs(self, model, inputs):
        return self._policy

    def _token_normalizer(self, inputs):
        # Compare the summed loss; normalisation is a framework concern.
        return torch.tensor(1.0)

    def _log_dppo_metrics(self, keep, mask, loss):
        self.masked_fraction = (((1 - keep) * mask).sum() / mask.sum()).item()

    @classmethod
    def build(cls, policy_logprobs, **kwargs):
        stub = cls.__new__(cls)
        cls.__init__(stub, policy_logprobs, **kwargs)
        return stub


def _both_backends(policy, behavior, advantages, mask, threshold=THRESHOLD):
    """Run the same numbers through each binding and return both losses."""
    policy_t = torch.tensor([policy])
    behavior_t = torch.tensor([behavior])
    advantages_t = torch.tensor([advantages])
    mask_t = torch.tensor([mask], dtype=torch.float)

    trl = _TrlStub.build(policy_t, threshold=threshold)._compute_loss(
        None,
        {
            "completion_mask": mask_t,
            "sampling_per_token_logps": behavior_t,
            "advantages": advantages_t,
            "prompt_ids": torch.zeros(1, 1, dtype=torch.long),
            "prompt_mask": torch.ones(1, 1, dtype=torch.float),
            "completion_ids": torch.zeros(1, len(mask), dtype=torch.long),
        },
    )
    prime = dppo_loss(
        trainer_logprobs=policy_t,
        inference_logprobs=behavior_t,
        advantages=advantages_t,
        loss_mask=mask_t,
        config=DPPOLossConfig(divergence_threshold=threshold),
    )
    return trl, prime.loss, prime.metrics


def _lp(p):
    return math.log(p)


def describe_the_same_batch_through_both_backends():
    def it_produces_the_same_loss_when_no_token_is_masked():
        trl, prime, _ = _both_backends([_lp(0.5)], [_lp(0.45)], [2.0], [1.0])
        assert torch.allclose(trl, prime, atol=1e-6)

    def it_produces_the_same_loss_when_the_trust_region_blocks_a_token():
        trl, prime, metrics = _both_backends([_lp(0.9)], [_lp(0.1)], [1.0], [1.0])
        assert torch.allclose(trl, prime, atol=1e-6)
        assert metrics["dppo_masked_fraction"].item() == 1.0

    def it_agrees_on_a_token_being_pulled_back_towards_the_sampler():
        trl, prime, metrics = _both_backends([_lp(0.9)], [_lp(0.1)], [-1.0], [1.0])
        assert torch.allclose(trl, prime, atol=1e-6)
        assert metrics["dppo_masked_fraction"].item() == 0.0

    def it_agrees_across_a_mixed_sequence():
        policy = [_lp(0.5), _lp(0.9), _lp(0.3), _lp(0.6)]
        behavior = [_lp(0.45), _lp(0.1), _lp(0.32), _lp(0.2)]
        trl, prime, _ = _both_backends(
            policy, behavior, [2.0, 1.0, -1.0, 1.0], [1.0, 1.0, 1.0, 1.0]
        )
        assert torch.allclose(trl, prime, atol=1e-6)

    def it_agrees_about_ignoring_padding():
        policy = [_lp(0.5), _lp(0.5)]
        behavior = [_lp(0.45), _lp(0.01)]
        trl, prime, _ = _both_backends(policy, behavior, [2.0, 99.0], [1.0, 0.0])
        assert torch.allclose(trl, prime, atol=1e-6)

    def it_agrees_at_every_threshold():
        policy = [_lp(0.5), _lp(0.9), _lp(0.3)]
        behavior = [_lp(0.45), _lp(0.1), _lp(0.32)]
        for threshold in (0.01, 0.1, 0.5, 0.9):
            trl, prime, _ = _both_backends(
                policy, behavior, [1.0, 1.0, -1.0], [1.0, 1.0, 1.0], threshold
            )
            assert torch.allclose(trl, prime, atol=1e-6), f"diverged at threshold {threshold}"


def describe_the_prime_rl_entry_point():
    """prime-rl reaches the recipe through a string in a TOML file.

    `CustomLossConfig` takes an import path and a kwargs dict and calls
    ``fn(inputs, **kwargs)``, so the integration is entirely un-typechecked: a
    rename here breaks a config file that nothing else knows about, and a
    misspelled kwarg would be a silently ignored knob. Both are cheap to pin.
    """

    #: The literal string that appears in prime-rl configs. Changing the function's
    #: name without changing this is the failure this guards against.
    IMPORT_PATH = "terminal_agents_rl.prime_rl_loss.dppo_prime_rl_loss"

    def it_resolves_from_the_import_path_configs_use():
        module_path, _, attribute = IMPORT_PATH.rpartition(".")
        module = importlib.import_module(module_path)
        assert callable(getattr(module, attribute))

    def it_refuses_a_misspelled_knob():
        with pytest.raises(TypeError):
            DPPOLossConfig(divergence_treshold=0.1)

    def it_refuses_a_threshold_that_masks_nothing():
        with pytest.raises(ValueError):
            DPPOLossConfig(divergence_threshold=0.0)
