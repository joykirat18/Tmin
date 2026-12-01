"""Interpret single-agent verifiers episodes without treating missing rewards as zero."""

from dataclasses import replace
from math import isfinite
from pathlib import Path

from verifiers.v1.episode import WireEpisode
from verifiers.v1.trace import Timing

from terminal_agents_rl import verifiers_runtime
from terminal_agents_rl.collection_summary import Assessment, Issue, Measurement
from terminal_agents_rl.collection_view import CollectionView, read_collection
from terminal_agents_rl.verifier_result import INFO_KEY, VerifierRecord
from terminal_agents_rl.verifiers_rollouts import verifiers_codec


def _timings(timing: Timing) -> tuple[Measurement, ...]:
    spans = (
        ("boot", timing.boot),
        ("setup", timing.setup),
        ("agent", timing.agent),
        ("finalize", timing.finalize),
        ("scoring", timing.scoring),
    )
    return tuple(
        Measurement(name, span.end - span.start)
        for name, span in spans
        if span.start > 0 and span.end >= span.start
    )


def _assess_episode(episode: WireEpisode) -> Assessment:
    """Conservative single-trace scoring; multi-agent aggregation needs an explicit policy."""
    issues = tuple(Issue(error.type, error.message) for error in episode.errors)
    if len(episode.traces) != 1:
        return Assessment(
            None, issues + (Issue("TraceCount", f"expected one trace, got {len(episode.traces)}"),)
        )
    trace = episode.traces[0]
    issues += tuple(Issue(error.type, error.message) for error in trace.errors)
    timings = _timings(trace.timing)
    rewards = tuple(trace.rewards.values())
    if not rewards or any(reward is None for reward in rewards):
        return Assessment(
            None, issues + (Issue("MissingReward", "no complete reward record"),), timings
        )
    if not isfinite(trace.reward):
        return Assessment(None, issues + (Issue("InvalidReward", "non-finite reward"),), timings)
    if not episode.ok or not trace.ok:
        return Assessment(
            None, issues + (Issue("UnsuccessfulEpisode", "episode or trace not ok"),), timings
        )
    return Assessment(trace.reward, issues, timings)


def assess_episode(episode: WireEpisode) -> Assessment:
    observation = _assess_episode(episode)
    if len(episode.traces) != 1 or INFO_KEY not in episode.traces[0].info:
        return observation
    record = VerifierRecord.model_validate(episode.traces[0].info[INFO_KEY])
    issues = observation.issues
    if record.status == "skipped":
        issues += (Issue("VerifierSkipped", record.reason or "skipped"),)
    if record.exit_code not in (None, 0):
        issues += (Issue("VerifierExitNonzero", f"exit {record.exit_code}"),)
    timings = observation.timings
    if record.duration_sec is not None:
        timings += (Measurement("verifier", record.duration_sec),)
    return replace(observation, verifier=record, issues=issues, timings=timings)


def read_verifiers_collection(collection: Path) -> CollectionView:
    """Read a single-agent collection without needing a server, model, or evaluator config."""
    verifiers_runtime.register()
    return read_collection(collection, codec=verifiers_codec(), assess=assess_episode)
