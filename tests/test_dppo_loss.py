"""The DPPO loss end to end, on the tensors the trainer actually passes.

`_compute_loss` is where the pieces are wired together, and a helper can be
correct while nothing calls it. These drive the real method with a stub
trainer, so the wiring is covered and not just the arithmetic.
"""

import math

import torch

from terminal_agents_rl.dppo import DPPOTrainer


class _StubTrainer(DPPOTrainer):
    """A `DPPOTrainer` with everything but `_compute_loss` replaced.

    Built with `__new__` so no model, dataset or accelerator is needed; only the
    handful of attributes the loss reads are set.
    """

    def __init__(self, policy_logprobs, threshold=0.1, divergence="tv"):
        self._policy = policy_logprobs
        self.args = type(
            "Args", (), {"divergence": divergence, "divergence_threshold": threshold}
        )()
        self._metrics = {"train": {}, "eval": {}}
        self.model = type("Model", (), {"training": True})()

    def _policy_logprobs(self, model, inputs):
        return self._policy

    def _token_normalizer(self, inputs):
        return torch.tensor(float(inputs["completion_mask"].sum()))

    def _log_dppo_metrics(self, keep, mask, loss):
        self.last_masked_fraction = (((1 - keep) * mask).sum() / mask.sum()).item()

    @classmethod
    def build(cls, policy_logprobs, **kwargs):
        trainer = cls.__new__(cls)
        cls.__init__(trainer, policy_logprobs, **kwargs)
        return trainer


def _inputs(behavior, advantages, mask):
    return {
        "completion_mask": torch.tensor([mask], dtype=torch.float),
        "sampling_per_token_logps": torch.tensor([behavior]),
        "advantages": torch.tensor([advantages]),
        "prompt_ids": torch.zeros(1, 1, dtype=torch.long),
        "prompt_mask": torch.ones(1, 1, dtype=torch.float),
        "completion_ids": torch.zeros(1, len(mask), dtype=torch.long),
    }


def describe_the_loss_the_trainer_computes():
    def it_is_the_negative_ratio_weighted_advantage_when_nothing_is_masked():
        # A wide threshold so the trust region keeps this token: ratio 2,
        # advantage 2, one active token -> -(2 * 2) / 1.
        policy = torch.tensor([[math.log(0.5)]])
        trainer = _StubTrainer.build(policy, threshold=0.5)
        loss = trainer._compute_loss(None, _inputs([math.log(0.25)], [2.0], [1.0]))
        assert loss.item() == -4.0

    def it_drops_a_token_the_trust_region_blocks():
        # Already far past the threshold and being pushed further out.
        policy = torch.tensor([[math.log(0.9)]])
        trainer = _StubTrainer.build(policy, threshold=0.05)
        loss = trainer._compute_loss(None, _inputs([math.log(0.1)], [1.0], [1.0]))
        assert loss.item() == 0.0
        assert trainer.last_masked_fraction == 1.0

    def it_keeps_a_token_being_pulled_back_towards_the_sampler():
        policy = torch.tensor([[math.log(0.9)]])
        trainer = _StubTrainer.build(policy, threshold=0.05)
        loss = trainer._compute_loss(None, _inputs([math.log(0.1)], [-1.0], [1.0]))
        assert loss.item() != 0.0
        assert trainer.last_masked_fraction == 0.0


def describe_tokens_the_sampler_could_not_score():
    def it_gives_them_a_unit_ratio_rather_than_treating_them_as_certain():
        # A NaN behaviour logprob must not become log p = 0; that would make the
        # ratio pi_theta itself and scale this token's gradient by its probability.
        policy = torch.tensor([[math.log(0.5)]])
        trainer = _StubTrainer.build(policy)
        loss = trainer._compute_loss(None, _inputs([float("nan")], [3.0], [1.0]))
        assert loss.item() == -3.0  # ratio exactly 1

    def it_produces_no_nan_in_the_loss():
        policy = torch.tensor([[math.log(0.5), math.log(0.2)]])
        trainer = _StubTrainer.build(policy)
        loss = trainer._compute_loss(
            None, _inputs([float("nan"), math.log(0.2)], [1.0, 1.0], [1.0, 1.0])
        )
        assert not torch.isnan(loss)

    def it_ignores_padding_outside_the_response():
        # The second position carries a huge advantage and sits outside the
        # response mask; only the first contributes, as if it were alone.
        policy = torch.tensor([[math.log(0.5), math.log(0.5)]])
        trainer = _StubTrainer.build(policy, threshold=0.5)
        padded = trainer._compute_loss(
            None, _inputs([math.log(0.25), math.log(0.01)], [2.0, 9.0], [1.0, 0.0])
        )
        assert padded.item() == -4.0  # the padded position contributes nothing
