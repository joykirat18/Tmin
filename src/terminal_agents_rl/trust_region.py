"""DPPO's trust region, independent of any training framework.

The algorithm is small and the frameworks are large, so it lives on its own:
these functions know about tensors and nothing else. Every backend imports from
here, so two of them cannot drift into computing different things and both
calling it DPPO.

The idea (arXiv:2602.04879): PPO clips against the policy one gradient step ago,
which is the wrong reference when the tokens came from an inference engine that
has already moved. DPPO centres the trust region on the sampler instead. The
importance ratio is measured against it, and clipping is replaced by a mask that
blocks an update only when a token is *both* already past a divergence threshold
*and* being pushed further out. Corrections back towards the sampler always
pass; that asymmetry is what makes PPO's clip work, and it is the one thing
separating this from a symmetric trust region.
"""

from __future__ import annotations

import enum

import torch


class Divergence(enum.StrEnum):
    """How to measure the gap between the sampler and the policy at one token."""

    TOTAL_VARIATION = "tv"
    KL = "kl"


def binary_divergence(
    behavior_logprobs: torch.Tensor, policy_logprobs: torch.Tensor, kind: Divergence | str
) -> torch.Tensor:
    """Per-token divergence between sampler and policy, Bernoulli approximation.

    Equations 13 and 14 of the paper: collapse the vocabulary to
    ``{sampled token, everything else}``, which needs only the two
    log-probabilities already at hand and no extra forward pass. They are clamped
    before exponentiating because padding carries sentinel values that would
    otherwise leave ``[0, 1]``.
    """
    mu = torch.exp(behavior_logprobs.clamp(min=-30.0, max=0.0))
    pi = torch.exp(policy_logprobs.clamp(min=-30.0, max=0.0))
    if kind == Divergence.TOTAL_VARIATION:
        return (mu - pi).abs()
    if kind == Divergence.KL:
        eps = 1e-9
        mu, pi = mu.clamp(eps, 1 - eps), pi.clamp(eps, 1 - eps)
        return mu * (mu.log() - pi.log()) + (1 - mu) * ((1 - mu).log() - (1 - pi).log())
    raise ValueError(f"Unknown divergence {kind!r}; expected one of {list(Divergence)}.")


def trust_region_mask(
    policy_logprobs: torch.Tensor,
    behavior_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    ratio: torch.Tensor,
    response_mask: torch.Tensor,
    kind: Divergence | str,
    threshold: float,
) -> torch.Tensor:
    """Equation 12: 1 for tokens that may still be updated, 0 for the rest.

    A token is blocked only when it is *both* outside the trust region and being
    pushed further out -- raising an already-too-likely token with a positive
    advantage, or suppressing an already-too-unlikely one with a negative
    advantage. Everything else, including every correction back towards the
    sampler, keeps its gradient.
    """
    with torch.no_grad():
        outside = binary_divergence(behavior_logprobs, policy_logprobs, kind) > threshold
        pushing_away = ((advantages > 0) & (ratio > 1.0)) | ((advantages < 0) & (ratio < 1.0))
        return (~(outside & pushing_away) & response_mask.bool()).to(policy_logprobs.dtype)


def as_behavior_policy(
    reported: torch.Tensor, policy_logprobs: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Fill in the positions where the sampler has nothing to say.

    An inference engine reports NaN for a token whose log-probability it could
    not provide, and padding sits outside the response mask entirely. Both must
    come out as *exactly* on-policy -- ratio 1, divergence 0 -- so they neither
    move the gradient nor trip the trust region. Substituting the policy's own
    detached log-probability does that; substituting zero would not, because a
    zero log-probability means certainty, and the ratio would become the policy's
    own probability.
    """
    on_policy = policy_logprobs.detach()
    within_response = mask.to(torch.bool) & ~torch.isnan(reported)
    return torch.where(within_response, torch.nan_to_num(reported, nan=0.0), on_policy)
