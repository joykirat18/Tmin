"""Single-agent score validity and phase timing interpretation."""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("verifiers.v1")

from verifiers.v1.clients import EvalClientConfig
from verifiers.v1.episode import WireEpisode
from verifiers.v1.types import SamplingConfig

from terminal_agents_rl import verifiers_runtime
from terminal_agents_rl.rollout_records import CollectionManifest
from terminal_agents_rl.rollout_store import open_store
from terminal_agents_rl.rollouts import Returned, RolloutRequest
from terminal_agents_rl.verifiers_collection import assess_episode, read_verifiers_collection
from terminal_agents_rl.verifiers_rollouts import VerifiersInput, verifiers_codec


def episode() -> WireEpisode:
    return WireEpisode.model_validate(
        {
            "task": {"type": "HarborTask", "data": {"prompt": "test"}},
            "ok": True,
            "traces": [
                {
                    "task": {"type": "HarborTask", "data": {"prompt": "test"}},
                    "agent": {"config": {}},
                    "ok": True,
                    "rewards": {"solved": {"score": 0, "weight": 1}},
                    "timing": {
                        "boot": {"start": 10, "end": 15},
                        "scoring": {"start": 20, "end": 23},
                    },
                }
            ],
        }
    )


def describe_verifiers_collection_assessment():
    def it_loads_broker_records_in_a_fresh_reader_process(tmp_path: Path) -> None:
        verifiers_runtime.register()
        payload = episode().model_dump(mode="json")
        payload["traces"][0]["agent"]["config"]["runtime"] = {"type": "local-broker"}
        value = WireEpisode.model_validate(payload)
        inputs = VerifiersInput({"prompt": "test"}, "fake", EvalClientConfig(), SamplingConfig())
        with open_store(tmp_path, CollectionManifest(settings={}), verifiers_codec()) as store:
            store.add_requests([RolloutRequest("a", inputs, 10, {"task": "a", "repeat": 0})])
            store.save_result(Returned("a", 15, value))
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "from pathlib import Path; import sys; "
                "from terminal_agents_rl.verifiers_collection import read_verifiers_collection; "
                "assert read_verifiers_collection(Path(sys.argv[1])).tasks[0].scored == 1",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == 0, completed.stderr

    def it_reads_scored_zero_and_measured_phases_through_the_public_view(tmp_path: Path) -> None:
        inputs = VerifiersInput({"prompt": "test"}, "fake", EvalClientConfig(), SamplingConfig())
        with open_store(tmp_path, CollectionManifest(settings={}), verifiers_codec()) as store:
            store.add_requests([RolloutRequest("a", inputs, 10, {"task": "a", "repeat": 0})])
            store.save_result(Returned("a", 15, episode()))
        summary = read_verifiers_collection(tmp_path).tasks[0]
        assert summary.rewards == (0,)
        assert summary.unscorable == 0
        assert summary.durations("setup") is None
        scoring = summary.durations("scoring")
        assert scoring is not None and scoring.maximum == 3

    @pytest.mark.parametrize(
        "mode",
        [
            "empty",
            "null",
            "partial",
            "nan",
            "trace_failed",
            "episode_failed",
            "no_trace",
            "multi_trace",
        ],
    )
    def it_does_not_turn_missing_or_invalid_scores_into_zero(mode: str) -> None:
        value = episode()
        trace = value.traces[0]
        if mode == "empty":
            trace.rewards.clear()
        elif mode == "null":
            trace.rewards["solved"] = None
        elif mode == "partial":
            trace.rewards["other"] = None
        elif mode == "nan":
            reward = trace.rewards["solved"]
            assert reward is not None
            reward.score = float("nan")
        elif mode == "trace_failed":
            trace.ok = False
        elif mode == "episode_failed":
            value.ok = False
        elif mode == "no_trace":
            value.traces.clear()
        else:
            value.traces.append(trace.model_copy(deep=True))
        assessment = assess_episode(value)
        assert assessment.reward is None
        assert assessment.issues
