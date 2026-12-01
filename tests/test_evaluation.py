import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from harbor.models.agent.context import AgentContext
from harbor.models.job.config import JobConfig

from terminal_agents_rl import evaluation
from terminal_agents_rl.cli import app
from terminal_agents_rl.eval_agent import EvaluationAgent
from terminal_agents_rl.eval_config import EvalSpec, ServerSettings
from terminal_agents_rl.vanillux import SUBMIT_MARKER


def spec(tmp_path, **kwargs):
    return EvalSpec(model="test/model", revision="a" * 40, output=tmp_path, **kwargs)


def tool(command, name="bash", id="call1"):
    return {
        "id": id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps({"command": command})},
    }


def describe_evaluation_plan():
    def it_keeps_exactly_the_reference_85_tasks_and_pins_the_dataset(tmp_path):
        config = JobConfig.model_validate(evaluation.harbor_config(spec(tmp_path), tmp_path, 0))
        assert len(config.tasks) == 85
        assert len({t.path for t in config.tasks}) == 85
        assert {t.git_commit_id for t in config.tasks} == {
            "f075e463472c7790b85793b392dff1fff20cc0e3"
        }
        exclusions = Path(evaluation.DATA).with_name("tblite_excluded_tasks.txt").read_text()
        excluded = {x for x in exclusions.splitlines() if x and not x.startswith("#")}
        assert not excluded & {t.path.name for t in config.tasks}
        assert config.environment.import_path == evaluation.broker.IMPORT_PATH
        assert config.n_concurrent_trials == 4
        assert config.retry.max_retries == 0
        assert config.agents[0].kwargs["settings"]["context_length"] == 65536

    def it_uses_distinct_repetition_seeds_without_changing_the_task_set(tmp_path):
        first = evaluation.harbor_config(spec(tmp_path), tmp_path, 0)
        second = evaluation.harbor_config(spec(tmp_path), tmp_path, 1)
        assert first["tasks"] == second["tasks"]
        assert first["agents"][0]["kwargs"]["seed"] != second["agents"][0]["kwargs"]["seed"]

    def it_does_not_download_or_borrow_for_a_cli_dry_run(tmp_path, monkeypatch):
        config = tmp_path / "eval.toml"
        config.write_text('model="test/model"\nrevision="abc"\noutput="runs"\n')
        monkeypatch.setattr(evaluation, "run", lambda *_: pytest.fail("started a run"))
        monkeypatch.setattr(evaluation, "prepare", lambda *_: pytest.fail("downloaded"))
        with pytest.raises(SystemExit, match="0"):
            app(["eval", str(config), "--dry-run"])
        assert not (tmp_path / "runs").exists()

    def it_passes_smoke_choices_from_the_cli_to_the_runner(tmp_path, monkeypatch):
        config = tmp_path / "eval.toml"
        config.write_text('model="test/model"\nrevision="abc"\noutput="runs"\n')
        received = []
        monkeypatch.setattr(evaluation, "run", lambda s: received.append(s))
        with pytest.raises(SystemExit, match="0"):
            app(["eval", str(config), "--smoke"])
        assert received[0].suite == "dev:trivial"
        assert received[0].repetitions == 1
        assert len(evaluation.tasks_for(received[0])) < 85


def describe_evaluation_server_parallelism():
    def it_preserves_gpu_count_as_tensor_parallelism_for_existing_configs(tmp_path):
        from terminal_agents_rl.eval_server import server_command

        command = server_command(spec(tmp_path, server={"gpu_count": 2}))
        assert command[command.index("--tensor-parallel-size") + 1] == "2"
        assert command[command.index("--data-parallel-size") + 1] == "1"

    def it_serves_data_parallel_replicas_on_the_borrowed_gpus(tmp_path):
        from terminal_agents_rl.eval_server import server_command

        server = {"gpu_count": 4, "tensor_parallel_size": 1, "data_parallel_size": 4}
        command = server_command(spec(tmp_path, server=server))
        assert command[command.index("--tensor-parallel-size") + 1] == "1"
        assert command[command.index("--data-parallel-size") + 1] == "4"

    def it_refuses_a_parallel_topology_that_does_not_match_the_gpu_allocation():
        with pytest.raises(ValueError, match="must equal gpu_count"):
            ServerSettings(gpu_count=4, tensor_parallel_size=2, data_parallel_size=4)


def describe_flashinfer_toolchain_preflight():
    def it_accepts_the_matching_compiler_headers_and_pytorch(tmp_path, monkeypatch):
        from terminal_agents_rl import eval_server

        toolkit = cuda_toolkit(tmp_path, 13000)
        monkeypatch.setenv("CUDA_HOME", str(toolkit))
        monkeypatch.setattr(eval_server, "_nvcc_version", lambda _: "13.0")
        monkeypatch.setattr(eval_server, "_torch_cuda_version", lambda: "13.0")
        eval_server.validate_flashinfer_toolchain(spec(tmp_path))

    def it_rejects_a_compiler_from_another_cuda_minor(tmp_path, monkeypatch):
        from terminal_agents_rl import eval_server

        toolkit = cuda_toolkit(tmp_path, 13000)
        monkeypatch.setenv("CUDA_HOME", str(toolkit))
        monkeypatch.setattr(eval_server, "_nvcc_version", lambda _: "13.3")
        monkeypatch.setattr(eval_server, "_torch_cuda_version", lambda: "13.0")
        with pytest.raises(RuntimeError, match="nvcc=13.3, headers=13.0, PyTorch=13.0"):
            eval_server.validate_flashinfer_toolchain(spec(tmp_path))

    def it_skips_cuda_toolchain_checks_for_the_native_sampler(tmp_path, monkeypatch):
        from terminal_agents_rl import eval_server

        monkeypatch.delenv("CUDA_HOME", raising=False)
        settings = spec(tmp_path, server={"flashinfer_sampler": False})
        eval_server.validate_flashinfer_toolchain(settings)

    def it_checks_before_borrowing_a_gpu(tmp_path, monkeypatch):
        from terminal_agents_rl import eval_server

        def reject(_):
            raise RuntimeError("bad CUDA toolchain")

        monkeypatch.setattr(eval_server, "validate_flashinfer_toolchain", reject)
        monkeypatch.setattr(
            eval_server.subprocess,
            "Popen",
            lambda *_args, **_kwargs: pytest.fail("borrowed a GPU"),
        )
        with pytest.raises(RuntimeError, match="bad CUDA toolchain"):
            with eval_server.serving(spec(tmp_path), tmp_path):
                pass


def cuda_toolkit(tmp_path, version):
    toolkit = tmp_path / "cuda"
    (toolkit / "bin").mkdir(parents=True)
    (toolkit / "bin/nvcc").write_text("")
    (toolkit / "bin/nvcc").chmod(0o755)
    (toolkit / "include").mkdir()
    (toolkit / "include/cuda_runtime_api.h").write_text(f"#define CUDART_VERSION {version}\n")
    return toolkit


def describe_evaluation_agent():
    def it_counts_the_rendered_context_and_caps_the_next_generation(tmp_path):
        requests = []

        def respond(request):
            payload = json.loads(request.content)
            requests.append((request.url.path, payload))
            if request.url.path == "/tokenize":
                return httpx.Response(200, json={"count": 65000})
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "THOUGHT: Done.",
                                "tool_calls": [tool(f"echo {SUBMIT_MARKER}")],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 65000, "completion_tokens": 100},
                },
            )

        agent = EvaluationAgent(tmp_path, "test", api_base="http://local")
        env = SimpleNamespace(
            exec=AsyncMock(
                return_value=SimpleNamespace(stdout=SUBMIT_MARKER, stderr="", return_code=0)
            )
        )
        context = AgentContext()

        async def run():
            agent.messages = [{"role": "user", "content": "task"}]
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                await agent._episode(client, env, context)
            agent._save(context)

        asyncio.run(run())
        assert requests[1][1]["max_tokens"] == 536
        assert requests[0][1]["tools"] == requests[1][1]["tools"]
        assert context.n_output_tokens == 100
        assert context.metadata["stop_reason"] == "submitted"
        assert len(env.exec.call_args_list) == 1

    def it_rejects_multiple_calls_without_executing_and_balances_the_history(tmp_path):
        agent = EvaluationAgent(tmp_path, "test", api_base="http://local")
        env = SimpleNamespace(exec=AsyncMock())
        message = {"role": "assistant", "tool_calls": [tool("true"), tool("false", id="call2")]}
        agent.messages = [message]
        assert not asyncio.run(agent._act(message, env))
        env.exec.assert_not_called()
        assert [m["tool_call_id"] for m in agent.messages[1:]] == ["call1", "call2"]

    def it_does_not_submit_when_reading_the_marker_from_a_file(tmp_path):
        agent = EvaluationAgent(tmp_path, "test", api_base="http://local")
        env = SimpleNamespace(
            exec=AsyncMock(
                return_value=SimpleNamespace(stdout=SUBMIT_MARKER, stderr="", return_code=0)
            )
        )
        assert not asyncio.run(agent._act({"tool_calls": [tool("cat README")]}, env))

    def it_records_timeout_feedback_and_allows_the_next_turn(tmp_path):
        agent = EvaluationAgent(tmp_path, "test", api_base="http://local")
        env = SimpleNamespace(exec=AsyncMock(side_effect=TimeoutError))
        assert not asyncio.run(agent._act({"tool_calls": [tool("sleep 999")]}, env))
        assert "timed out" in agent.messages[-1]["content"]


def describe_evaluation_reporting():
    def it_refuses_to_score_an_incomplete_or_infrastructure_failed_repetition(tmp_path):
        trial = tmp_path / "jobs/repeat-1/trial"
        trial.mkdir(parents=True)
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "task_name": "a",
                    "verifier_result": {"rewards": {"reward": 0}},
                    "exception_info": {"exception_type": "EnvironmentStartError"},
                }
            )
        )
        report = evaluation.summarize(tmp_path, ["a", "b"], 1)
        assert not report["complete"]
        assert report["mean_accuracy"] is None
        assert report["repetitions"][0]["missing"] == ["b"]
        assert "a" in report["repetitions"][0]["errors"]

    def it_scores_verified_model_failures_as_zero(tmp_path):
        trial = tmp_path / "jobs/repeat-1/trial"
        trial.mkdir(parents=True)
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "task_name": "a",
                    "verifier_result": {"rewards": {"reward": 0}},
                    "exception_info": None,
                }
            )
        )
        report = evaluation.summarize(tmp_path, ["a"], 1)
        assert report["complete"]
        assert report["mean_accuracy"] == 0


def describe_episode_limits():
    def it_saves_a_context_stop_without_requesting_an_overlong_completion(tmp_path, monkeypatch):
        from terminal_agents_rl import eval_agent

        calls = []

        async def respond(client, url, payload):
            calls.append(url)
            return {"count": 65536}

        monkeypatch.setattr(eval_agent, "post", respond)
        agent = EvaluationAgent(tmp_path, "test", api_base="http://local")
        env = SimpleNamespace(exec=AsyncMock())
        context = AgentContext()
        asyncio.run(agent.run("task", env, context))
        assert calls == ["http://local/tokenize"]
        env.exec.assert_not_called()
        assert context.metadata["stop_reason"] == "context"
        assert json.loads((tmp_path / "usage.json").read_text())["stop_reason"] == "context"

    def it_saves_api_errors_and_propagates_them_to_harbor(tmp_path, monkeypatch):
        from terminal_agents_rl import eval_agent

        async def fail(*args):
            raise RuntimeError("server failed")

        monkeypatch.setattr(eval_agent, "post", fail)
        agent = EvaluationAgent(tmp_path, "test", api_base="http://local")
        context = AgentContext()
        with pytest.raises(RuntimeError, match="server failed"):
            asyncio.run(agent.run("task", SimpleNamespace(), context))
        assert context.metadata["stop_reason"] == "error"
        assert (tmp_path / "trajectory.json").exists()


def describe_run_identity():
    def it_numbers_new_invocations_and_never_reuses_existing_outputs(tmp_path, monkeypatch):
        monkeypatch.setattr(evaluation, "git", lambda *args: "abc123")
        first = evaluation.allocate_run(spec(tmp_path))
        second = evaluation.allocate_run(spec(tmp_path))
        assert first.name.startswith("r0001_")
        assert second.name.startswith("r0002_")
        assert first != second


def describe_server_teardown():
    def it_stops_the_worker_group_before_returning_the_borrowed_gpu(tmp_path):
        import os
        import signal
        import subprocess
        import sys
        import time

        import psutil

        (tmp_path / "spec.json").write_text(spec(tmp_path).model_dump_json())
        # Stand in for vLLM with a parent that spawns its own long-lived worker.
        fake_server = (
            "import subprocess,sys,time; from pathlib import Path; "
            "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
            f"Path({str(tmp_path / 'child.pid')!r}).write_text(str(p.pid)); time.sleep(60)"
        )
        wrapper = (
            "from terminal_agents_rl import eval_server as s; "
            "from pathlib import Path; import sys; "
            f"s.server_command=lambda spec:[sys.executable,'-c',{fake_server!r}]; "
            f"s.worker(Path({str(tmp_path)!r}))"
        )
        process = subprocess.Popen([sys.executable, "-c", wrapper])
        try:
            deadline = time.monotonic() + 20
            while not (tmp_path / "child.pid").exists() and time.monotonic() < deadline:
                time.sleep(0.1)
            child_pid = int((tmp_path / "child.pid").read_text())
            os.kill(process.pid, signal.SIGTERM)
            assert process.wait(timeout=20) == 0
            assert (
                not psutil.pid_exists(child_pid) or psutil.Process(child_pid).status() == "zombie"
            )
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=20)


def describe_task_time_budgets():
    def it_scores_the_verifier_outcome_after_the_agents_task_timeout(tmp_path):
        trial = tmp_path / "jobs/repeat-1/trial"
        trial.mkdir(parents=True)
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "task_name": "a",
                    "verifier_result": {"rewards": {"reward": 0}},
                    "exception_info": {"exception_type": "AgentTimeoutError"},
                }
            )
        )
        report = evaluation.summarize(tmp_path, ["a"], 1)
        assert report["complete"]
        assert report["mean_accuracy"] == 0
        assert report["repetitions"][0]["outcomes"]["a"]["error"]


def describe_harbor_metric_bookkeeping():
    @pytest.mark.parametrize("suite", ["tblite", "dev:trivial"])
    def it_registers_a_metric_for_every_source_used_by_trial_completion(tmp_path, suite):
        from harbor.job import Job

        config = JobConfig.model_validate(
            evaluation.harbor_config(spec(tmp_path, suite=suite), tmp_path, 0)
        )
        metrics = asyncio.run(Job._resolve_metrics(config, config.tasks))
        for task in config.tasks:
            source = task.source or "adhoc"
            # This is the lookup Harbor's trial-END hook performs after reward 1.
            assert metrics[source][0].compute([{"reward": 1.0}]) == {"mean": 1.0}


def describe_partial_credit():
    def it_keeps_valid_fractional_rewards_without_counting_a_full_pass(tmp_path):
        trial = tmp_path / "jobs/repeat-1/trial"
        trial.mkdir(parents=True)
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "task_name": "a",
                    "verifier_result": {"rewards": {"reward": 0.75}},
                    "exception_info": None,
                }
            )
        )
        report = evaluation.summarize(tmp_path, ["a"], 1)
        assert report["complete"]
        assert report["mean_accuracy"] == 0
        assert report["repetitions"][0]["outcomes"]["a"]["reward"] == 0.75


def adapter(tmp_path, base="test/model", rank=32):
    directory = tmp_path / "e0015-step21"
    directory.mkdir()
    (directory / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "base_model_name_or_path": base, "r": rank})
    )
    (directory / "adapter_model.safetensors").write_bytes(b"")
    return directory


def describe_selected_task_evaluation():
    def it_routes_only_the_selected_tasks_to_the_loaded_adapter(tmp_path):
        directory = adapter(tmp_path)
        settings = spec(tmp_path, task_names=["log-summary"], adapter=directory)
        config = JobConfig.model_validate(evaluation.harbor_config(settings, tmp_path, 0))
        assert [task.path.name for task in config.tasks] == ["log-summary"]
        assert config.tasks[0].git_commit_id == "f075e463472c7790b85793b392dff1fff20cc0e3"
        assert config.agents[0].model_name == settings.served_name

    def it_rejects_unknown_tasks_before_downloading_or_serving(tmp_path):
        with pytest.raises(ValueError, match="Unknown TB-Lite"):
            evaluation.harbor_config(spec(tmp_path, task_names=["typo"]), tmp_path, 0)

    @pytest.mark.parametrize("names", [[], ["log-summary", "log-summary"]])
    def it_rejects_empty_or_duplicate_selections(tmp_path, names):
        with pytest.raises(ValueError):
            spec(tmp_path, task_names=names)

    def it_clears_the_selection_when_the_cli_requests_a_smoke(tmp_path, monkeypatch):
        config = tmp_path / "eval.toml"
        config.write_text(
            'model="test/model"\nrevision="abc"\noutput="runs"\ntask_names=["log-summary"]\n'
        )
        received = []
        monkeypatch.setattr(evaluation, "run", lambda settings: received.append(settings))
        with pytest.raises(SystemExit, match="0"):
            app(["eval", str(config), "--smoke"])
        assert received[0].task_names is None
        assert received[0].suite == "dev:trivial"


def describe_serving_a_trained_adapter():
    def it_serves_the_adapter_under_its_own_id_and_asks_for_its_recorded_rank(tmp_path):
        from terminal_agents_rl import eval_server

        directory = adapter(tmp_path, rank=32)
        command = eval_server.server_command(spec(tmp_path, adapter=directory))
        assert "--enable-lora" in command
        assert command[command.index("--max-lora-rank") + 1] == "32"
        assert command[command.index("--lora-modules") + 1] == f"e0015-step21={directory}"

    def it_leaves_the_server_untouched_when_no_adapter_is_configured(tmp_path):
        from terminal_agents_rl import eval_server

        assert "--enable-lora" not in eval_server.server_command(spec(tmp_path))

    def it_asks_harbor_for_the_adapter_rather_than_the_base_model(tmp_path):
        directory = adapter(tmp_path)
        config = evaluation.harbor_config(spec(tmp_path, adapter=directory), tmp_path, 0)
        assert config["agents"][0]["model_name"] == "e0015-step21"
        assert (
            evaluation.harbor_config(spec(tmp_path), tmp_path, 0)["agents"][0]["model_name"]
            == "test/model"
        )

    def it_refuses_an_adapter_trained_on_a_different_base(tmp_path):
        directory = adapter(tmp_path, base="other/model")
        with pytest.raises(ValueError, match="other/model"):
            spec(tmp_path, adapter=directory).adapter_config()

    def it_resolves_the_adapter_against_the_configuration_and_checks_it_on_read(tmp_path):
        directory = adapter(tmp_path, base="test/model")
        config = tmp_path / "eval.toml"
        config.write_text(
            'model="test/model"\nrevision="abc"\noutput="runs"\nadapter="e0015-step21"\n'
        )
        assert EvalSpec.read(config).adapter == directory.resolve()

    def it_refuses_a_configuration_naming_an_adapter_that_is_not_one(tmp_path):
        (tmp_path / "empty").mkdir()
        config = tmp_path / "eval.toml"
        config.write_text('model="test/model"\nrevision="abc"\noutput="runs"\nadapter="empty"\n')
        with pytest.raises(ValueError, match="adapter_config.json"):
            EvalSpec.read(config)
