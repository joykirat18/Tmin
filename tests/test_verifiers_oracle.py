"""Reference solutions through the same server and executor as policy rollouts."""

import asyncio
import json
import os
import shutil
from pathlib import Path

import pytest

pytest.importorskip("verifiers.v1")

from verifiers.v1.clients import EvalClientConfig
from verifiers.v1.envs.single_agent import SingleAgentEnvConfig
from verifiers.v1.episode import WireEpisode
from verifiers.v1.errors import HarnessError
from verifiers.v1.serve import EnvClient, EnvServer
from verifiers.v1.tasksets.harbor.taskset import HarborData
from verifiers.v1.types import SamplingConfig
from verifiers.v1.utils.loaders import harness_class, load_taskset

from terminal_agents_rl import verifiers_runtime
from terminal_agents_rl.persistent_rollouts import run_pending
from terminal_agents_rl.rollout_execution import execute
from terminal_agents_rl.rollout_records import CollectionManifest
from terminal_agents_rl.rollout_store import open_store
from terminal_agents_rl.rollouts import Returned, RolloutRequest, RolloutResult
from terminal_agents_rl.verifier_result import INFO_KEY as VERIFIER_INFO_KEY
from terminal_agents_rl.verifier_result import VerifierRecord
from terminal_agents_rl.verifiers_oracle import OracleHarness, solution_directory
from terminal_agents_rl.verifiers_rollouts import VerifiersInput, VerifiersRunner, verifiers_codec


def oracle_config() -> SingleAgentEnvConfig:
    verifiers_runtime.register()
    return SingleAgentEnvConfig.model_validate(
        {
            "taskset": {"id": "tarl-vanillux-v2", "suite": "dev:trivial"},
            "agent": {
                "harness": {"id": "tarl-oracle", "timeout_sec": 30},
                "runtime": {"type": "local-broker", "workdir": "/workspace"},
                "timeout": {"rollout": 60},
            },
        }
    )


async def persistent_oracle_pass(
    root: Path, repeats: tuple[int, ...], stop_after_one: bool = False
) -> list[RolloutResult[WireEpisode]]:
    config = oracle_config()
    server = EnvServer(config, address="tcp://127.0.0.1:0", max_concurrent=2)
    serving = asyncio.create_task(server.run())
    client = EnvClient(address=server.address)
    manifest = CollectionManifest(
        settings={"model": "oracle", "env": config.model_dump(mode="json")}
    )
    try:
        await client.wait_for_server_startup(timeout=30)
        requests = [
            RolloutRequest(
                f"{task.data.name}/{repeat}",
                VerifiersInput(
                    task_data=task.data.model_dump(mode="json"),
                    model="oracle",
                    client=EvalClientConfig(
                        base_url="http://127.0.0.1:1", api_key_var="UNUSED_ORACLE_KEY"
                    ),
                    sampling=SamplingConfig(),
                ),
                timeout_sec=180,
                metadata={"task": task.data.name, "repeat": repeat},
            )
            for task in load_taskset(config.taskset)
            for repeat in repeats
        ]
        with open_store(root, manifest, verifiers_codec()) as store:
            store.add_requests(requests)
            async with run_pending(
                store, VerifiersRunner(client), concurrency=1 if stop_after_one else 2
            ) as stream:
                async for _ in stream:
                    if stop_after_one:
                        break
            return list(store.iter_results())
    finally:
        await client.close()
        serving.cancel()
        await serving


def describe_oracle_harness():
    @pytest.mark.broker
    @pytest.mark.skipif(not os.environ.get("TARL_ORACLE_OUTPUT"), reason="opt-in broker test")
    def it_returns_a_failed_episode_for_a_broken_verifier_without_losing_other_work() -> None:
        root = Path(os.environ["TARL_ORACLE_OUTPUT"])
        workspace = Path(__file__).resolve().parents[1] / "workspace"
        assert root.is_absolute() and root.resolve() == root and root.is_relative_to(workspace)

        async def scenario() -> None:
            config = oracle_config()
            task = next(iter(load_taskset(config.taskset)))
            broken = root / "broken-task"
            shutil.copytree(task.data.task_dir, broken)
            (broken / "tests" / "test.sh").write_text(
                "#!/bin/bash\necho broken-verifier >&2\nexit 2\n"
            )
            data = task.data.model_dump(mode="json")
            data["task_dir"] = str(broken)
            server = EnvServer(config, address="tcp://127.0.0.1:0", max_concurrent=2)
            serving = asyncio.create_task(server.run())
            client = EnvClient(address=server.address)
            try:
                await client.wait_for_server_startup(timeout=30)
                inputs = [
                    VerifiersInput(
                        task_data=payload,
                        model="oracle",
                        client=EvalClientConfig(
                            base_url="http://127.0.0.1:1", api_key_var="UNUSED_ORACLE_KEY"
                        ),
                        sampling=SamplingConfig(),
                    )
                    for payload in (data, task.data.model_dump(mode="json"))
                ]
                requests = [
                    RolloutRequest(key, value, 180)
                    for key, value in zip(("broken", "healthy"), inputs)
                ]
                async with execute(requests, VerifiersRunner(client), concurrency=2) as stream:
                    results = {result.request_id: result async for result in stream}
                failed, healthy = results["broken"], results["healthy"]
                assert isinstance(failed, Returned) and isinstance(healthy, Returned)
                assert not failed.value.ok and healthy.value.ok
                trace = failed.value.traces[0]
                assert trace.rewards["solved"] is None
                assert trace.errors[-1].type == "TaskError"
                record = VerifierRecord.model_validate(trace.info[VERIFIER_INFO_KEY])
                assert record.status == "failed" and record.exit_code == 2
                assert "broken-verifier" in record.stderr_tail
                assert healthy.value.traces[0].reward == 1
                for key, result in results.items():
                    assert isinstance(result, Returned)
                    with (root / f"{key}-verifier-episode.json").open("x") as artifact:
                        artifact.write(result.value.model_dump_json())
            finally:
                await client.close()
                serving.cancel()
                await serving

        asyncio.run(scenario())

    @pytest.mark.broker
    @pytest.mark.skipif(not os.environ.get("TARL_ORACLE_OUTPUT"), reason="opt-in broker test")
    def it_resumes_and_extends_a_persisted_collection_across_server_restarts() -> None:
        root = Path(os.environ["TARL_ORACLE_OUTPUT"]) / "collection"
        workspace = Path(__file__).resolve().parents[1] / "workspace"
        assert root.is_absolute() and root.resolve() == root
        assert root.is_relative_to(workspace)

        first = asyncio.run(persistent_oracle_pass(root, (0, 1), stop_after_one=True))
        assert len(first) == 1
        saved = {path: path.read_bytes() for path in (root / "results").glob("*.json")}
        resumed = asyncio.run(persistent_oracle_pass(root, (0, 1)))
        assert len(resumed) == 4
        extended = asyncio.run(persistent_oracle_pass(root, (0, 1, 2)))
        assert len(extended) == 6
        for result in extended:
            assert isinstance(result, Returned), result
            assert result.value.ok
            assert result.value.traces[0].reward == 1.0
            assert not result.value.traces[0].calls
        assert all(path.read_bytes() == payload for path, payload in saved.items())
        assert len({r.request_id for r in extended}) == 6

    def it_loads_through_the_public_plugin_interface() -> None:
        assert harness_class("tarl-oracle") is OracleHarness
        harness = oracle_config().agent.harness
        assert harness is not None
        assert harness.id == "tarl-oracle"

    def it_rejects_missing_solutions_before_running_commands(tmp_path: Path) -> None:
        data = HarborData(task_dir=str(tmp_path), prompt="missing")
        with pytest.raises(HarnessError, match="no reference solution"):
            solution_directory(data)

    @pytest.mark.broker
    @pytest.mark.skipif(not os.environ.get("TARL_ORACLE_OUTPUT"), reason="opt-in broker test")
    def it_scores_independent_repeats_through_the_real_server() -> None:
        output = Path(os.environ["TARL_ORACLE_OUTPUT"])
        workspace = Path(__file__).resolve().parents[1] / "workspace"
        assert output.is_absolute() and output.resolve() == output
        assert output.is_relative_to(workspace)
        output.mkdir(parents=True, exist_ok=True)

        async def scenario() -> None:
            config = oracle_config()
            server = EnvServer(config, address="tcp://127.0.0.1:0", max_concurrent=2)
            serving = asyncio.create_task(server.run())
            client = EnvClient(address=server.address)
            try:
                await client.wait_for_server_startup(timeout=30)
                tasks = list(load_taskset(config.taskset))
                requests = [
                    RolloutRequest(
                        f"{task.data.name}/{repeat}",
                        VerifiersInput(
                            task_data=task.data.model_dump(mode="json"),
                            model="oracle",
                            client=EvalClientConfig(
                                base_url="http://127.0.0.1:1", api_key_var="UNUSED_ORACLE_KEY"
                            ),
                            sampling=SamplingConfig(),
                        ),
                        timeout_sec=180,
                    )
                    for task in tasks
                    for repeat in (4, 7)
                ]
                async with execute(requests, VerifiersRunner(client), concurrency=2) as stream:
                    results = [result async for result in stream]
                for index, result in enumerate(results):
                    assert isinstance(result, Returned), result
                    with (output / f"episode-{index}.json").open("x") as artifact:
                        json.dump(
                            {
                                "request_id": result.request_id,
                                "episode": result.value.model_dump(mode="json"),
                            },
                            artifact,
                        )
                    assert result.value.ok, result.value.errors
                    assert len(result.value.traces) == 1
                    trace = result.value.traces[0]
                    assert trace.reward == 1.0, trace.errors
                    assert trace.info["oracle"]["exit_code"] == 0
                    verifier = VerifierRecord.model_validate(trace.info[VERIFIER_INFO_KEY])
                    assert verifier.status == "completed" and verifier.reward_source is not None
                    assert not trace.calls
                assert len(results) == 4
                assert {r.request_id for r in results} == {r.id for r in requests}
                assert len({r.value.id for r in results if isinstance(r, Returned)}) == 4
                assert (
                    len(
                        {
                            r.value.traces[0].info["oracle"]["runtime_name"]
                            for r in results
                            if isinstance(r, Returned)
                        }
                    )
                    == 4
                )
            finally:
                await client.close()
                serving.cancel()
                await serving

        asyncio.run(scenario())
