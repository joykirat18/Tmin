"""Typed adapter for the verifiers installation in prime-rl's environment."""

from dataclasses import dataclass

from pydantic import JsonValue, TypeAdapter
from verifiers.v1.clients import ClientConfig
from verifiers.v1.episode import WireEpisode
from verifiers.v1.serve import EnvClient
from verifiers.v1.types import SamplingConfig

from terminal_agents_rl.rollout_records import RolloutCodec
from terminal_agents_rl.rollouts import RolloutRequest, RolloutResult


@dataclass(frozen=True)
class VerifiersInput:
    """Full task data and inference settings for one independent episode.

    The connected env server owns the taskset/harness/runtime configuration.
    Do not mutate task data or configuration objects while requests are executing.
    """

    task_data: dict[str, JsonValue]
    model: str
    client: ClientConfig
    sampling: SamplingConfig


@dataclass(frozen=True)
class VerifiersRunner:
    """Borrow an already connected client; its caller owns startup and shutdown."""

    client: EnvClient

    async def __call__(self, request: VerifiersInput) -> WireEpisode:
        return await self.client.run(
            task_data=request.task_data,
            model=request.model,
            client=request.client,
            sampling=request.sampling,
        )


def verifiers_codec() -> RolloutCodec[VerifiersInput, WireEpisode]:
    """Build serializers after registering the taskset/runtime plugins."""
    return RolloutCodec(
        TypeAdapter(RolloutRequest[VerifiersInput]),
        TypeAdapter[RolloutResult[WireEpisode]](RolloutResult[WireEpisode]),
    )
