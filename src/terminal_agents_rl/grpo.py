"""GRPO with the same context ceiling as DPPO.

TRL's own GRPO trainer is entirely usable; the one thing it does that caps
episode length is materialise the whole ``tokens x vocabulary`` logits tensor to
extract one number per position. This is that trainer with the slice-at-a-time
computation mixed in, so a GRPO run and a DPPO run have the same ceiling and
the measured budgets in the model catalog mean the same thing for both.

Without it the catalog would be quietly wrong for half the algorithms: a run
would accept a context the measurement said was fine and then run out of memory
partway through.
"""

from __future__ import annotations

from trl import GRPOConfig, GRPOTrainer

from terminal_agents_rl.logprobs import ChunkedLogprobs

__all__ = ["ChunkedGRPOTrainer", "GRPOConfig"]


class ChunkedGRPOTrainer(ChunkedLogprobs, GRPOTrainer):
    """TRL's GRPO, scoring sampled tokens a slice at a time."""
