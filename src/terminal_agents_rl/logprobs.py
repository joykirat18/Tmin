"""Scoring sampled tokens without materialising the whole logits tensor.

The obvious way to get ``log π(y_t)`` is to run the model, take its logits, and
log-softmax them. That tensor is ``tokens × vocabulary``, and Qwen3.5's
vocabulary is 248,320 entries, so it costs about **half a megabyte per token**
in bfloat16 -- 4 GB for an 8k episode, 32 GB for a 64k one, before autograd
keeps a second copy for the backward pass. It is the single reason a long
episode does not fit on a 48 GB card, and no amount of gradient checkpointing
elsewhere touches it.

Nothing needs all those logits at once. Only one number per position survives:
the log-probability of the token that was actually sampled. So the transformer
runs once over the whole sequence, and the output head is then applied a slice
at a time, each slice recomputed during the backward pass rather than stored.
Peak memory becomes ``chunk × vocabulary`` instead of ``tokens × vocabulary``,
which is flat in episode length.

This is the same trick TMax buys from Liger's tiled GRPO loss
(``--liger_grpo_loss_chunk_size 8``), written out here so it applies to our own
loss and carries no extra dependency.
"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint
from trl.trainer.utils import entropy_from_logits, selective_log_softmax

#: Positions scored per slice. 1024 keeps the head's working set near 0.5 GB
#: while staying large enough that the matmul is not launch-bound.
DEFAULT_CHUNK_SIZE = 1024


def sampled_token_logprobs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    num_sampled: int,
    temperature: float = 1.0,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> torch.Tensor:
    """``log π_θ`` at each of the last *num_sampled* tokens of *input_ids*.

    Equivalent to running the model, dropping the final position, keeping the
    last *num_sampled* logits, dividing by *temperature* and gathering the
    sampled tokens -- but without ever holding more than *chunk_size* positions'
    worth of vocabulary at a time.

    Args:
        model: the policy, wrapped in whatever PEFT and distributed layers.
        input_ids: prompt and completion, concatenated.
        attention_mask: the matching mask.
        num_sampled: how many trailing positions to score.
        temperature: the sampling temperature the logits were produced at.
        chunk_size: positions per slice. Smaller is more memory-frugal and slower.

    Returns:
        Tensor of shape ``(batch, num_sampled)``, differentiable.
    """
    logps, _ = sampled_token_scores(
        model, input_ids, attention_mask, num_sampled, temperature, chunk_size, with_entropy=False
    )
    return logps


def sampled_token_scores(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    num_sampled: int,
    temperature: float = 1.0,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    with_entropy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Log-probabilities and, optionally, per-position entropy.

    Entropy is also one number per position, so it slices on exactly the same
    terms. Computing it here rather than falling back to the unchunked path is
    what lets plain GRPO have a long context too: TRL's own loss always asks for
    entropy, for logging if nothing else.
    """
    body, head = _body_and_head(model)
    hidden = body(
        input_ids=input_ids, attention_mask=attention_mask, use_cache=False
    ).last_hidden_state

    # Position t's logits predict token t+1, so the states that score the last
    # `num_sampled` tokens are the `num_sampled` positions ending one before the end.
    states = hidden[:, -(num_sampled + 1) : -1, :]
    # When the model's layers are spread across GPUs, the hidden states come out
    # on whichever card holds the last layer, while the ids never left the first.
    targets = input_ids[:, -num_sampled:].to(states.device)

    scored = [
        _score_slice(
            head,
            states[:, start : start + chunk_size, :],
            targets[:, start : start + chunk_size],
            temperature,
            with_entropy,
        )
        for start in range(0, num_sampled, chunk_size)
    ]
    logps = torch.cat([piece[0] for piece in scored], dim=1)
    entropies = torch.cat([piece[1] for piece in scored], dim=1) if with_entropy else None
    return logps, entropies


def _score_slice(head, states, targets, temperature: float, with_entropy: bool):
    """Scores for one slice, recomputed rather than stored.

    ``checkpoint`` is what makes this worth doing: without it the slice's logits
    would simply be retained for the backward pass and we would be back to
    holding the whole tensor, one piece at a time.
    """
    if not torch.is_grad_enabled():
        return _scores(head, states, targets, temperature, with_entropy)
    # `determinism_check="none"`: the default compares recomputed tensor metadata
    # against the forward pass, which does not survive saved tensors being parked
    # on the host by an activation-offload hook. The recomputation here is a
    # matmul and a softmax over the same inputs; there is nothing to catch.
    return checkpoint(
        _scores,
        head,
        states,
        targets,
        temperature,
        with_entropy,
        use_reentrant=False,
        determinism_check="none",
    )


def _scores(head, states, targets, temperature: float, with_entropy: bool):
    logits = head(states) / temperature
    logps = selective_log_softmax(logits, targets)
    return (logps, entropy_from_logits(logits)) if with_entropy else (logps, None)


def _body_and_head(model):
    """The transformer stack and the output projection, past every wrapper.

    ``get_decoder`` and ``get_output_embeddings`` are ``PreTrainedModel`` API, so
    this does not depend on a particular architecture -- which matters, because
    Qwen3.5 checkpoints are multimodal and their language model is nested one
    level deeper than a plain causal LM's.
    """
    base = model
    while not hasattr(base, "get_decoder"):
        nested = getattr(base, "module", None) or getattr(base, "base_model", None)
        if nested is None:
            raise TypeError(f"Cannot find a PreTrainedModel inside {type(model).__name__}.")
        base = nested
    return base.get_decoder(), base.get_output_embeddings()


class ChunkedLogprobs:
    """Mixin replacing TRL's logprob computation with the slice-at-a-time one.

    Mixed into both trainers, because the ceiling it lifts is the same for both.
    Not applied by patching TRL, so the stock behaviour is still one `super()`
    call away and a reader can see which one is in force.
    """

    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        compute_aux_loss=False,
        **kwargs,
    ):
        # A mixture-of-experts auxiliary loss needs the router outputs, which the
        # output head does not see; multimodal inputs need the parts of the
        # forward this skips. Both fall back rather than being silently wrong.
        if compute_aux_loss or any(value is not None for value in kwargs.values()):
            return super()._get_per_token_logps_and_entropies(
                model,
                input_ids,
                attention_mask,
                logits_to_keep,
                batch_size,
                compute_entropy,
                compute_aux_loss,
                **kwargs,
            )
        logps, entropies = sampled_token_scores(
            model,
            input_ids,
            attention_mask,
            num_sampled=logits_to_keep,
            temperature=self.temperature,
            chunk_size=getattr(self.args, "logprob_chunk_size", DEFAULT_CHUNK_SIZE),
            with_entropy=compute_entropy,
        )
        return logps, entropies, None
