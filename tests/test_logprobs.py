"""Scoring sampled tokens a slice at a time."""

import pytest
import torch
from torch import nn

from terminal_agents_rl import logprobs


class _Body(nn.Module):
    """A stand-in transformer whose hidden state is a known function of position."""

    def __init__(self, hidden: int, vocab: int):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        return type("Out", (), {"last_hidden_state": self.embed(input_ids)})()


class _Policy(nn.Module):
    """The smallest thing shaped like the model `sampled_token_logprobs` expects."""

    def __init__(self, hidden=8, vocab=32):
        super().__init__()
        self.body = _Body(hidden, vocab)
        self.head = nn.Linear(hidden, vocab, bias=False)

    def get_decoder(self):
        return self.body

    def get_output_embeddings(self):
        return self.head


def _reference(policy, ids, num_sampled, temperature=1.0):
    """The unchunked computation, spelled out the way TRL spells it."""
    hidden = policy.body(ids).last_hidden_state
    logits = policy.head(hidden)[:, :-1, :][:, -num_sampled:, :] / temperature
    return torch.gather(logits.log_softmax(-1), 2, ids[:, -num_sampled:].unsqueeze(-1)).squeeze(-1)


@pytest.fixture
def policy():
    torch.manual_seed(0)
    return _Policy()


def describe_scoring_in_slices():
    def it_matches_the_unchunked_computation(policy):
        ids = torch.randint(0, 32, (1, 20))
        got = logprobs.sampled_token_logprobs(
            policy, ids, torch.ones_like(ids), num_sampled=12, chunk_size=5
        )
        assert torch.allclose(got, _reference(policy, ids, 12), atol=1e-6)

    def it_gives_the_same_answer_at_every_chunk_size(policy):
        ids = torch.randint(0, 32, (1, 20))
        answers = [
            logprobs.sampled_token_logprobs(
                policy, ids, torch.ones_like(ids), num_sampled=12, chunk_size=n
            )
            for n in (1, 3, 12, 64)
        ]
        for other in answers[1:]:
            assert torch.allclose(answers[0], other, atol=1e-6)

    def it_returns_one_number_per_sampled_token(policy):
        ids = torch.randint(0, 32, (2, 20))
        got = logprobs.sampled_token_logprobs(
            policy, ids, torch.ones_like(ids), num_sampled=7, chunk_size=3
        )
        assert got.shape == (2, 7)

    def it_honours_the_sampling_temperature(policy):
        ids = torch.randint(0, 32, (1, 20))
        got = logprobs.sampled_token_logprobs(
            policy, ids, torch.ones_like(ids), num_sampled=12, temperature=0.7, chunk_size=5
        )
        assert torch.allclose(got, _reference(policy, ids, 12, temperature=0.7), atol=1e-6)

    def it_stays_differentiable_through_the_slices(policy):
        ids = torch.randint(0, 32, (1, 20))
        got = logprobs.sampled_token_logprobs(
            policy, ids, torch.ones_like(ids), num_sampled=12, chunk_size=5
        )
        got.sum().backward()
        assert policy.head.weight.grad is not None
        assert torch.isfinite(policy.head.weight.grad).all()


def describe_finding_the_model_inside_its_wrappers():
    def it_looks_through_peft_and_distributed_layers(policy):
        wrapped = type("Wrapper", (), {"base_model": type("Inner", (), {"module": policy})()})()
        body, head = logprobs._body_and_head(wrapped)
        assert body is policy.body and head is policy.head

    def it_says_so_when_there_is_no_model_to_find():
        with pytest.raises(TypeError, match="PreTrainedModel"):
            logprobs._body_and_head(object())


def describe_a_model_whose_layers_live_on_different_devices():
    def it_moves_the_target_ids_to_wherever_the_hidden_states_ended_up(policy, monkeypatch):
        """The failure this guards against only appears with `device_map="auto"`.

        There the ids stay on the first card and the hidden states come out on
        the last, and `gather` refuses to mix devices. A meta-device stand-in
        reproduces the mismatch without needing two GPUs.
        """
        ids = torch.randint(0, 32, (1, 12))
        moved = {}

        real_body = policy.body.forward

        def elsewhere(input_ids, attention_mask=None, use_cache=False):
            out = real_body(input_ids, attention_mask, use_cache)
            moved["device"] = out.last_hidden_state.device
            return out

        monkeypatch.setattr(policy.body, "forward", elsewhere)
        got = logprobs.sampled_token_logprobs(
            policy, ids, torch.ones_like(ids), num_sampled=6, chunk_size=3
        )
        assert got.device == moved["device"]


def describe_entropy_alongside_the_log_probabilities():
    def it_matches_the_unchunked_entropy(policy):
        from trl.trainer.utils import entropy_from_logits

        ids = torch.randint(0, 32, (1, 20))
        hidden = policy.body(ids).last_hidden_state
        expected = entropy_from_logits(policy.head(hidden)[:, :-1, :][:, -12:, :])
        _, got = logprobs.sampled_token_scores(
            policy, ids, torch.ones_like(ids), num_sampled=12, chunk_size=5, with_entropy=True
        )
        assert torch.allclose(got, expected, atol=1e-5)

    def it_returns_nothing_when_not_asked(policy):
        ids = torch.randint(0, 32, (1, 20))
        _, entropies = logprobs.sampled_token_scores(
            policy, ids, torch.ones_like(ids), num_sampled=12
        )
        assert entropies is None

    def it_does_not_change_the_log_probabilities(policy):
        ids = torch.randint(0, 32, (1, 20))
        plain, _ = logprobs.sampled_token_scores(
            policy, ids, torch.ones_like(ids), num_sampled=12, chunk_size=5
        )
        with_it, _ = logprobs.sampled_token_scores(
            policy, ids, torch.ones_like(ids), num_sampled=12, chunk_size=5, with_entropy=True
        )
        assert torch.equal(plain, with_it)


def describe_which_trainers_get_the_chunked_path():
    def it_is_mixed_into_both_algorithms_so_they_share_a_ceiling():
        from terminal_agents_rl.dppo import DPPOTrainer
        from terminal_agents_rl.grpo import ChunkedGRPOTrainer

        assert issubclass(DPPOTrainer, logprobs.ChunkedLogprobs)
        assert issubclass(ChunkedGRPOTrainer, logprobs.ChunkedLogprobs)
