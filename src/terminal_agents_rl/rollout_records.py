"""Versioned collection identity and typed, deterministic rollout serialization."""

import json
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from terminal_agents_rl.rollouts import RolloutRequest, RolloutResult


class CollectionManifest(BaseModel):
    """Immutable behavioral/provenance settings; concurrency is not collection identity.

    Callers supply resolved model, taskset, harness, sampling, and code identities.
    Store credential environment-variable names, never resolved credentials.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    version: Literal[1] = 1
    settings: dict[str, JsonValue]


def canonical_json(payload: bytes) -> bytes:
    """Canonical object ordering for immutable-record conflict detection."""
    return (
        json.dumps(json.loads(payload), sort_keys=True, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode()


@dataclass(frozen=True)
class RolloutCodec[Input, Output]:
    """Explicit payload types keep storage independent of optional verifiers imports."""

    requests: TypeAdapter[RolloutRequest[Input]]
    results: TypeAdapter[RolloutResult[Output]]

    def encode_request(self, request: RolloutRequest[Input]) -> bytes:
        payload = self.requests.dump_json(request, warnings="error")
        self.requests.validate_json(payload)
        return canonical_json(payload)

    def encode_result(self, result: RolloutResult[Output]) -> bytes:
        payload = self.results.dump_json(result, warnings="error")
        self.results.validate_json(payload)
        return canonical_json(payload)
