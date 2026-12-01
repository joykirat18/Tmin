"""DPPO -- the trust region TMax trains with (arXiv:2602.04879).

PPO's clipping asks how far the policy has moved from *itself one gradient step
ago*. In an asynchronous RL setup that is the wrong reference: the tokens being
scored were sampled by the inference engine, whose distribution has already
drifted from the trainer's. DPPO makes the sampler the reference. Two changes
follow, and nothing else does:

1. The ratio is ``π_θ / μ``, where ``μ`` is the rollout policy -- here, the
   log-probabilities vLLM reported while it generated the tokens.
2. Clipping is replaced by a per-token mask. A token is dropped only when the
   policy has already diverged past a threshold ``δ`` **and** the gradient would
   push it further away. An update that moves a token back towards the sampler
   is never blocked, which is the asymmetry that makes PPO's clip work; DPPO
   keeps it while removing the symmetric squashing.

Divergence is measured on a Bernoulli collapse of the vocabulary into
``{sampled token, everything else}``: it needs only the two log-probabilities
already at hand, so the trust region costs no extra forward pass.

The trust region only has work to do when the policy can actually drift from
the sampler. TMax gets that drift from asynchronous rollouts, which run up to
four steps behind the learner. With synchronous, single-pass generation the two
policies are the same one and ``dppo/masked_fraction`` sits at zero -- correct,
but not a test of anything. Raise ``epochs_per_batch`` to reproduce the drift on
one node.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from trl import GRPOConfig, GRPOTrainer

from terminal_agents_rl.logprobs import DEFAULT_CHUNK_SIZE, ChunkedLogprobs
from terminal_agents_rl.trust_region import Divergence, as_behavior_policy, trust_region_mask


@dataclass
class DPPOConfig(GRPOConfig):
    """GRPO's configuration, plus the two knobs that define DPPO's trust region."""

    divergence: str = field(
        default=Divergence.TOTAL_VARIATION,
        metadata={"help": "Divergence defining the trust region: 'tv' or 'kl'."},
    )
    logprob_chunk_size: int = field(
        default=DEFAULT_CHUNK_SIZE,
        metadata={
            "help": (
                "Positions scored per slice when computing log-probabilities. Bounds the "
                "output head's working set, which otherwise grows with episode length and "
                "is what limits context. Smaller is more frugal and slower."
            )
        },
    )
    divergence_threshold: float = field(
        default=0.1,
        metadata={
            "help": (
                "Trust-region radius δ. The paper uses 0.15-0.2 for total variation "
                "and 0.05 for KL; smaller values mask more tokens."
            )
        },
    )

    def __post_init__(self):
        super().__post_init__()
        if self.divergence_threshold <= 0.0:
            raise ValueError(f"divergence_threshold must be > 0, got {self.divergence_threshold}.")
        if not self.use_vllm:
            raise ValueError(
                "DPPO measures divergence against the rollout policy, so it requires vLLM."
            )
        # TRL's own vLLM correction multiplies the loss by a second π_θ/μ ratio.
        # DPPO already *is* that correction, with its own trust region.
        self.vllm_importance_sampling_correction = False
        self._reject_unimplemented_options()

    def _reject_unimplemented_options(self) -> None:
        """Refuse settings this loss does not honour, instead of ignoring them.

        The DPPO loss is written out in full rather than reusing GRPO's, so the
        options GRPO layers on top of its policy term -- the entropy bonus and
        the high-entropy token filter -- have no effect here. Silently doing
        nothing with a knob someone deliberately turned is worth a day of
        confusion; saying so costs a line.
        """
        unimplemented = {
            "entropy_coef": (self.entropy_coef, 0.0),
            "use_adaptive_entropy": (self.use_adaptive_entropy, False),
            "top_entropy_quantile": (self.top_entropy_quantile, 1.0),
        }
        offenders = [name for name, (value, default) in unimplemented.items() if value != default]
        if offenders:
            raise ValueError(
                f"DPPO does not implement {', '.join(sorted(offenders))}. "
                "These shape GRPO's policy term, which DPPO replaces outright. "
                "Leave them at their defaults, or use loss_fn=grpo."
            )


class DPPOTrainer(ChunkedLogprobs, GRPOTrainer):
    """GRPO with the sampler, not the previous policy, as the trust-region centre."""

    args: DPPOConfig

    def _compute_loss(self, model, inputs):
        completion_mask = inputs["completion_mask"]
        mask = (
            completion_mask if "tool_mask" not in inputs else completion_mask * inputs["tool_mask"]
        )
        behavior_logprobs = inputs.get("sampling_per_token_logps")
        if behavior_logprobs is None:
            raise RuntimeError(
                "DPPO needs the log-probabilities vLLM reported during rollout, but the trainer "
                "did not record any. Generation must run through vLLM."
            )

        policy_logprobs = self._policy_logprobs(model, inputs)
        advantages = inputs["advantages"]
        if advantages.dim() == 1:
            advantages = advantages.unsqueeze(1)

        behavior_logprobs = as_behavior_policy(behavior_logprobs, policy_logprobs, mask)
        ratio = torch.exp(policy_logprobs - behavior_logprobs)
        keep = trust_region_mask(
            policy_logprobs=policy_logprobs,
            behavior_logprobs=behavior_logprobs,
            advantages=advantages,
            ratio=ratio,
            response_mask=mask,
            kind=self.args.divergence,
            threshold=self.args.divergence_threshold,
        )

        # Equation 11. No clipping: the mask is the entire trust region.
        per_token_loss = -keep * ratio * advantages
        loss = (per_token_loss * mask).sum() / self._token_normalizer(inputs)
        self._log_dppo_metrics(keep, mask, loss)
        return loss

    def _policy_logprobs(self, model, inputs) -> torch.Tensor:
        """log π_θ at the sampled tokens, with gradient."""
        input_ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], dim=1)
        attention_mask = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], dim=1)
        logprobs, _, _ = self._get_per_token_logps_and_entropies(
            model, input_ids, attention_mask, inputs["completion_ids"].size(1)
        )
        return logprobs

    def _token_normalizer(self, inputs) -> torch.Tensor:
        """Divide by the token count of the whole accumulated batch, as DAPO does.

        Averaging per sequence would let a long completion contribute less per
        token than a short one, which is the length bias DAPO removed.
        """
        normalizer = inputs["num_items_in_batch"].clamp(min=1.0) / self.accelerator.num_processes
        if self.model.training:
            normalizer = (
                normalizer
                * self.current_gradient_accumulation_steps
                / self.args.steps_per_generation
            )
        return normalizer

    def _log_dppo_metrics(self, keep: torch.Tensor, mask: torch.Tensor, loss: torch.Tensor) -> None:
        """Record how much of the batch the trust region is rejecting.

        This is the number to watch: a masked fraction near zero means δ is doing
        nothing, and one near one means the policy has run away from the sampler.
        """
        mode = "train" if self.model.training else "eval"
        active = mask.sum().clamp(min=1.0)
        self._metrics[mode]["dppo/masked_fraction"].append(
            (((1 - keep) * mask).sum() / active).item()
        )
        self._metrics[mode]["policy_loss"].append(loss.detach().item())
