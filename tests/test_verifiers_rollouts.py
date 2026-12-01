"""Exercise the adapter through the real EnvClient serialization and transport."""

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("verifiers", reason="requires prime-rl's environment")

import msgpack
import zmq
import zmq.asyncio
from verifiers.v1.clients import EvalClientConfig
from verifiers.v1.serve import EnvClient
from verifiers.v1.serve.types import RunRequest
from verifiers.v1.types import SamplingConfig

from terminal_agents_rl.rollout_execution import execute
from terminal_agents_rl.rollout_store import open_store
from terminal_agents_rl.rollouts import Returned, RolloutRequest
from terminal_agents_rl.screening import Evaluator, ScreeningTask, screen
from terminal_agents_rl.verifiers_rollouts import VerifiersInput, VerifiersRunner, verifiers_codec


def describe_verifiers_execution():
    def it_screens_only_missing_cells_through_the_real_client(tmp_path: Path) -> None:
        async def scenario() -> None:
            context = zmq.asyncio.Context()
            socket = context.socket(zmq.ROUTER)
            port = socket.bind_to_random_port("tcp://127.0.0.1")
            client = EnvClient(address=f"tcp://127.0.0.1:{port}")
            received: list[RunRequest] = []

            async def respond() -> None:
                for _ in range(6):
                    identity, request_id, method, payload = await socket.recv_multipart()
                    assert method == b"run"
                    request = RunRequest.model_validate(msgpack.unpackb(payload, raw=False))
                    received.append(request)
                    response = {
                        "success": True,
                        "episode": {
                            "task": {"type": "HarborTask", "data": request.task_data},
                            "ok": False,
                            "errors": [{"type": "TaskError", "message": "unscorable"}],
                            "traces": [],
                        },
                    }
                    await socket.send_multipart(
                        [identity, request_id, msgpack.packb(response, use_bin_type=True)]
                    )

            server = asyncio.create_task(respond())
            try:
                tasks = [
                    ScreeningTask(
                        f"task-{index}",
                        VerifiersInput(
                            task_data={"prompt": f"task {index}", "idx": index},
                            model="screening-test",
                            client=EvalClientConfig(
                                base_url="http://localhost:1", api_key_var="TEST_KEY"
                            ),
                            sampling=SamplingConfig(temperature=0.7),
                        ),
                    )
                    for index in (82, 96)
                ]
                binding = Evaluator(
                    VerifiersRunner(client),
                    verifiers_codec(),
                    {"model": "screening-test", "transport": "test-responder"},
                    5.0,
                )
                for repeats, expected in ((2, 4), (2, 0), (3, 2)):
                    receipt = await screen(
                        collection=tmp_path,
                        tasks=tasks,
                        evaluator=binding,
                        repeats=repeats,
                        concurrency=2,
                    )
                    assert receipt.executed_now == expected
                await asyncio.wait_for(server, timeout=5)
                assert (
                    sorted(request.task_data["idx"] for request in received) == [82] * 3 + [96] * 3
                )
                assert all(request.model == "screening-test" for request in received)
                assert all(request.sampling.temperature == 0.7 for request in received)
                with open_store(tmp_path, binding.manifest(), binding.codec) as store:
                    results = list(store.iter_results())
                assert len(results) == 6
                for result in results:
                    assert isinstance(result, Returned)
                    assert not result.value.ok
                    assert result.value.errors[0].type == "TaskError"
            finally:
                server.cancel()
                await asyncio.gather(server, return_exceptions=True)
                await client.close()
                socket.close(linger=0)
                context.term()

        asyncio.run(scenario())

    def it_sends_exact_tasks_and_settings_and_preserves_errored_episodes() -> None:
        async def scenario() -> None:
            context = zmq.asyncio.Context()
            socket = context.socket(zmq.ROUTER)
            port = socket.bind_to_random_port("tcp://127.0.0.1")
            client = EnvClient(address=f"tcp://127.0.0.1:{port}")

            async def respond() -> None:
                for _ in range(2):
                    identity, request_id, method, payload = await socket.recv_multipart()
                    assert method == b"run"
                    request = RunRequest.model_validate(msgpack.unpackb(payload, raw=False))
                    assert request.model == "oracle-test"
                    assert request.sampling.temperature == 0.7
                    assert request.task_data == {"prompt": "task A", "idx": 82}
                    response = {
                        "success": True,
                        "episode": {
                            "task": {"type": "HarborTask", "data": request.task_data},
                            "ok": False,
                            "errors": [{"type": "TaskError", "message": "unscorable"}],
                            "traces": [],
                        },
                    }
                    await socket.send_multipart(
                        [identity, request_id, msgpack.packb(response, use_bin_type=True)]
                    )

            server = asyncio.create_task(respond())
            try:
                inputs = VerifiersInput(
                    task_data={"prompt": "task A", "idx": 82},
                    model="oracle-test",
                    client=EvalClientConfig(base_url="http://localhost:1", api_key_var="TEST_KEY"),
                    sampling=SamplingConfig(temperature=0.7),
                )
                requests = [RolloutRequest(key, inputs, 5) for key in ("A/4", "A/7")]
                async with execute(requests, VerifiersRunner(client), concurrency=2) as stream:
                    results = [result async for result in stream]
                await server
                assert {result.request_id for result in results} == {"A/4", "A/7"}
                for result in results:
                    assert isinstance(result, Returned)
                    assert not result.value.ok
                    assert result.value.errors[0].type == "TaskError"
            finally:
                server.cancel()
                await asyncio.gather(server, return_exceptions=True)
                await client.close()
                socket.close(linger=0)
                context.term()

        asyncio.run(scenario())
