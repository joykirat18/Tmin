"""The reward artifact contract, independent of the sandbox and evaluation framework."""

import pytest

from terminal_agents_rl.verifier_result import MAX_REWARD_BYTES, RewardSource, parse_reward


def describe_strict_reward_artifacts():
    @pytest.mark.parametrize(
        "source,payload,expected",
        [
            ("reward.txt", b"0\n", 0.0),
            ("reward.txt", b" 0.75 ", 0.75),
            ("reward.json", b"0", 0.0),
            ("reward.json", b'{"reward":1,"accuracy":0.5}', {"reward": 1.0, "accuracy": 0.5}),
            ("reward.json", b'{"a":0.2,"b":0.3}', {"a": 0.2, "b": 0.3}),
        ],
    )
    def it_preserves_valid_scalar_and_named_scores(
        source: RewardSource, payload: bytes, expected: object
    ) -> None:
        assert parse_reward(payload, source) == expected

    @pytest.mark.parametrize(
        "payload", [b"", b" \n", b"broken", b"nan", b"inf", b"-inf", b"1e999", b"\xff"]
    )
    def it_rejects_invalid_text_instead_of_returning_zero(payload: bytes) -> None:
        with pytest.raises(ValueError):
            parse_reward(payload, "reward.txt")

    @pytest.mark.parametrize(
        "payload",
        [
            b"",
            b"{}",
            b"[]",
            b"null",
            b"true",
            b'"0"',
            b"{bad",
            b"NaN",
            b'{"a":null}',
            b'{"a":1e999}',
        ],
    )
    def it_rejects_invalid_json_instead_of_falling_back(payload: bytes) -> None:
        with pytest.raises(ValueError):
            parse_reward(payload, "reward.json")

    def it_rejects_oversized_artifacts() -> None:
        with pytest.raises(ValueError, match="size"):
            parse_reward(b"0" * (MAX_REWARD_BYTES + 1), "reward.txt")
