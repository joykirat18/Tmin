"""DPPO as a prime-rl loss function.

prime-rl's loss interface is a good fit for this algorithm: a ``LossInputs``
already carries ``trainer_logprobs`` and ``inference_logprobs`` as separate
fields, which is exactly the ratio DPPO is defined on. Under TRL the same two
numbers had to be dug out of an internal dictionary.

The reason to have a second backend at all is context length. TRL has no
sequence parallelism, so the longest episode a policy can train on is whatever
fits one card's activation memory -- 16k for a 9B, 8k for a 27B. prime-rl shards
parameters *and* the sequence across the same device mesh, which is what puts
TMax's 65,536 within reach at those sizes.

This module imports nothing from prime-rl. Its loss functions take a dataclass
and return a dataclass, so the binding is a matter of shape, and keeping it
import-free means the recipe stays testable in this project's own environment.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from terminal_agents_rl.trust_region import Divergence, trust_region_mask


@dataclass(frozen=True)
class DPPOLossConfig:
    """The two knobs that define the trust region.

    Mirrors the shape of prime-rl's own loss configs so it can slot into their
    config union unchanged.
    """

    divergence: str = Divergence.TOTAL_VARIATION
    divergence_threshold: float = 0.1

    def __post_init__(self) -> None:
        if self.divergence_threshold <= 0.0:
            raise ValueError(f"divergence_threshold must be > 0, got {self.divergence_threshold}.")


@dataclass(frozen=True)
class DPPOLossOutputs:
    """What the loss reports back: the scalar, and what the mask did."""

    loss: torch.Tensor
    metrics: dict[str, torch.Tensor]


def dppo_loss(
    trainer_logprobs: torch.Tensor,
    inference_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    config: DPPOLossConfig,
    loss_weights: torch.Tensor | None = None,
) -> DPPOLossOutputs:
    """Equation 11: ``-E[M_t · r_t · A_t]``, with no clipping.

    Takes the tensors rather than prime-rl's ``LossInputs`` so it can be tested
    without that package installed; :func:`as_prime_rl_loss_fn` adapts it.

    Note what is *not* here. There is no clipped second term, because the mask is
    the entire trust region, and no KL regulariser, because the recipe sets its
    coefficient to zero. A symmetric trust region -- masking whenever the
    divergence is large, in either direction -- would be a different algorithm;
    the asymmetry is the point.
    """
    ratio = torch.exp(trainer_logprobs - inference_logprobs)
    keep = trust_region_mask(
        policy_logprobs=trainer_logprobs,
        behavior_logprobs=inference_logprobs,
        advantages=advantages,
        ratio=ratio,
        response_mask=loss_mask,
        kind=config.divergence,
        threshold=config.divergence_threshold,
    )

    per_token_loss = -keep * advantages * ratio
    if loss_weights is not None:
        per_token_loss = per_token_loss * loss_weights
    loss = (per_token_loss * loss_mask).sum()

    trainable = loss_mask.sum().clamp(min=1.0)
    return DPPOLossOutputs(
        loss=loss,
        metrics={
            # The number to watch: zero means the threshold is doing nothing,
            # one means the policy has run away from the sampler.
            "dppo_masked_fraction": ((1 - keep) * loss_mask).sum() / trainable,
            "dppo_mean_ratio": (ratio * loss_mask).sum() / trainable,
        },
    )


def dppo_prime_rl_loss(inputs, **kwargs):
    """The entry point prime-rl imports, in the signature it calls.

    prime-rl's ``CustomLossConfig`` takes an import path and a dict of kwargs and
    calls ``fn(inputs, **kwargs)``, so this is the whole integration -- no fork of
    prime-rl, no entry in its config union::

        [loss]
        type = "custom"
        import_path = "terminal_agents_rl.prime_rl_loss.dppo_prime_rl_loss"
        kwargs = { divergence = "total_variation", divergence_threshold = 0.1 }

    The kwargs become a :class:`DPPOLossConfig`, so a typo in the TOML is a
    ``TypeError`` at setup rather than a silently ignored key.
    """
    from prime_rl.trainer.rl.loss import LossOutputs

    outputs = dppo_loss(
        trainer_logprobs=inputs.trainer_logprobs,
        inference_logprobs=inputs.inference_logprobs,
        advantages=inputs.advantages,
        loss_mask=inputs.loss_mask,
        config=DPPOLossConfig(**kwargs),
        loss_weights=inputs.loss_weights,
    )
    return LossOutputs(loss=outputs.loss, metrics=outputs.metrics)
