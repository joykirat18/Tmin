"""One shard of the TMax 13K v1.1 ZPD screen through the durable screening grid.

    run.py CONFIG.toml

Adapted from an earlier internal screening script, with these properties:

- **The training harness, verbatim.** ``[harness]`` is passed through to Vanillux v2 unchanged,
  and the rollout limit is training's ``env.agent.timeout.rollout``. The scoring limit is each
  task's own, as in training. A pass rate measured here is then the one training would see.
- **Native serving.** vLLM starts directly on this process's ``CUDA_VISIBLE_DEVICES``.
- **A persistent workspace.** Outputs go under ``TARL_WORKSPACE`` (default ``<repo>/workspace``),
  which must not be disposable (overlay/rootfs/tmpfs) storage. Config paths starting with
  ``workspace/`` resolve into it.
- **A sandbox broker** named by ``DSB_URL``/``DSB_AUTH_TOKEN`` (or ``DSB_SOCKET``).

Results land in ``workspace/experiments/zpd_screen_4b/collections/<name>``
as they arrive.

With ``target`` set, cells are chosen by ``adaptive.py``: one sequential pass that confirms ZPD
tasks as early as possible and stops starting tasks once ``target`` are confirmed or in stage 2.
Saved cells are reused on restart. Without it, the full grid of ``repeats`` per task is filled
(the smoke configs).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
import tomllib
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import cast

import adaptive  # this directory: run.py runs as a script
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter
from renderers.configs import Qwen35RendererConfig
from verifiers.v1.clients import TrainClientConfig
from verifiers.v1.envs.single_agent import SingleAgentEnvConfig
from verifiers.v1.episode import WireEpisode
from verifiers.v1.serve import EnvClient, EnvServer
from verifiers.v1.types import SamplingConfig
from verifiers.v1.utils.loaders import load_taskset

from terminal_agents_rl import broker, verifiers_runtime
from terminal_agents_rl.collection_view import CollectionView, read_collection
from terminal_agents_rl.eval_config import AgentSettings, EvalSpec, ServerSettings
from terminal_agents_rl.eval_server import _stop_worker, wait_ready
from terminal_agents_rl.evaluation import allocate_run, now, snapshot_source, write_json
from terminal_agents_rl.rollout_execution import execute as execute_cells
from terminal_agents_rl.rollout_records import RolloutCodec
from terminal_agents_rl.rollout_store import RolloutStore, open_store
from terminal_agents_rl.rollouts import Returned, RolloutRequest, RolloutResult
from terminal_agents_rl.screening import Evaluator, ScreeningTask, screen
from terminal_agents_rl.screening_plan import plan_requests
from terminal_agents_rl.verifiers_collection import assess_episode

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORKSPACE = Path(os.environ.get("TARL_WORKSPACE", ROOT / "workspace"))
OUTPUT = WORKSPACE / "experiments" / HERE.name
# The v1.1 verifiers declare [verifier].timeout_sec = 300; the end-to-end cap leaves room for it.
SCORING_SEC = 300


class Timeouts(BaseModel):
    model_config = ConfigDict(extra="forbid")
    build: int = Field(ge=1)
    rollout: int = Field(ge=1)

    @property
    def end_to_end(self) -> int:
        return self.build + self.rollout + SCORING_SEC + 60


class RuntimeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cpu: int = Field(ge=1)
    memory: int = Field(ge=1)


class SamplingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    temperature: float = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    max_tokens: int = Field(ge=1)

    def verifiers(self) -> SamplingConfig:
        return SamplingConfig(**self.model_dump())


class ScreenSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    model: str
    revision: str
    tokenizer: str
    """A Hugging Face model id or a local tokenizer directory."""
    task_root: Path
    tasks_file: Path
    collection: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    repeats: int = Field(ge=1)
    target: int | None = Field(default=None, ge=1)
    peer: str | None = None
    """Another shard's config name; its confirmed tasks count toward ``target`` (a shared total)."""
    concurrency: int = Field(ge=1)
    seed: int = Field(ge=0)
    server: ServerSettings
    harness: dict[str, JsonValue]
    runtime: RuntimeSpec
    sampling: SamplingSpec
    timeouts: Timeouts

    @classmethod
    def read(cls, path: Path) -> ScreenSpec:
        spec = cls.model_validate(tomllib.loads(path.read_text()))
        spec.task_root = in_workspace(spec.task_root).resolve(strict=True)
        spec.tasks_file = (path.resolve().parent / spec.tasks_file).resolve(strict=True)
        return spec


def in_workspace(path: Path) -> Path:
    """A config path under ``workspace/`` resolved into ``TARL_WORKSPACE``."""
    if path.parts[:1] == ("workspace",):
        return WORKSPACE.joinpath(*path.parts[1:])
    return path


def excluded_at_runtime() -> set[str]:
    """Tasks taken out mid-screen (``manifests/excluded-runtime.json``), e.g. disk-fillers."""
    path = HERE / "manifests/excluded-runtime.json"
    return set(json.loads(path.read_text())["tasks"]) if path.exists() else set()


def task_names(path: Path) -> list[str]:
    names = json.loads(path.read_text())["tasks"]
    excluded = excluded_at_runtime()
    names = [name for name in names if name not in excluded]
    if not names or not all(isinstance(name, str) for name in names):
        raise ValueError(f"manifest has no task names: {path}")
    if len(names) != len(set(names)):
        raise ValueError(f"manifest has duplicate task names: {path}")
    return names


def environment(spec: ScreenSpec, names: list[str]) -> SingleAgentEnvConfig:
    verifiers_runtime.register()
    return SingleAgentEnvConfig.model_validate(
        {
            "taskset": {"id": "tarl-vanillux-v2", "tasks_dir": str(spec.task_root), "tasks": names},
            "agent": {
                "harness": {"id": "tarl-vanillux-v2", **spec.harness},
                "runtime": {
                    "type": "local-broker",
                    "build_timeout_sec": spec.timeouts.build,
                    **spec.runtime.model_dump(),
                },
                "timeout": {"rollout": spec.timeouts.rollout},
            },
        }
    )


def model_client(spec: ScreenSpec) -> TrainClientConfig:
    return TrainClientConfig(
        base_url=f"http://127.0.0.1:{spec.server.port}/v1",
        api_key_var="VLLM_API_KEY",
        renderer=Qwen35RendererConfig(thinking_retention="all"),
        renderer_model_name=str(spec.tokenizer),
        multiplex=256,
    )


def load_task_data(
    config: SingleAgentEnvConfig, names: list[str]
) -> dict[str, dict[str, JsonValue]]:
    """Task data keyed by directory name (v1.1's [task].name carries a ``tmax/`` prefix)."""
    data = {
        Path(task.data.task_dir).name: cast(dict[str, JsonValue], task.data.model_dump(mode="json"))
        for task in load_taskset(config.taskset)
    }
    if set(data) != set(names):
        raise RuntimeError("taskset did not load exactly the manifest")
    return data


def named_task_codec() -> RolloutCodec[str, WireEpisode]:
    return RolloutCodec(
        TypeAdapter(RolloutRequest[str]),
        TypeAdapter[RolloutResult[WireEpisode]](RolloutResult[WireEpisode]),
    )


def collection_view(collection: Path) -> CollectionView:
    return read_collection(collection, codec=named_task_codec(), assess=assess_episode)


def evaluator(
    spec: ScreenSpec,
    config: SingleAgentEnvConfig,
    client: EnvClient,
    task_data: dict[str, dict[str, JsonValue]],
) -> Evaluator[str, WireEpisode]:
    inference = model_client(spec)
    sampling = spec.sampling.verifiers()

    async def run(name: str) -> WireEpisode:
        return await client.run(
            task_data=task_data[name], model=spec.model, client=inference, sampling=sampling
        )

    return Evaluator(
        run=run,
        codec=named_task_codec(),
        settings={
            "implementation": "zpd_screen-v1",
            "corpus": "tmax-13k-v1.1",
            "model": spec.model,
            "revision": spec.revision,
            "seed": spec.seed,
            "agent": config.agent.model_dump(mode="json"),
            "client": inference.model_dump(mode="json"),
            "sampling": spec.sampling.model_dump(mode="json"),
        },
        timeout_sec=spec.timeouts.end_to_end,
    )


def outcome(result: RolloutResult[WireEpisode]) -> adaptive.Outcome:
    """Passed, failed, or None when the cell errored or the verifier gave no score."""
    if not isinstance(result, Returned):
        return None
    reward = assess_episode(result.value).reward
    return None if reward is None else reward > 0


def peer_confirmed(peer: str | None):
    """The other shard's confirmed count, from its newest run's progress.json (0 if unknown)."""

    def read() -> int:
        if peer is None:
            return 0
        runs = sorted((OUTPUT / "runs" / peer).glob("r0*"), key=lambda p: p.stat().st_mtime)
        try:
            return int(json.loads((runs[-1] / "progress.json").read_text())["zpd"])
        except (IndexError, OSError, ValueError, KeyError):
            return 0

    return read


# Seconds to hold a slot after an image build fails, before the task is offered a new repeat.
BUILD_RETRY_SEC = 120


def build_failed(result: RolloutResult[WireEpisode], codec: RolloutCodec) -> bool:
    """The broker could not build the task's image, so the rollout never started."""
    return b"could not build sandbox image" in codec.encode_result(result)


def removed_for_disk(result: RolloutResult[WireEpisode], codec: RolloutCodec) -> bool:
    """The host's disk guard force-removed the sandbox mid-rollout."""
    return b"runtime container is missing" in codec.encode_result(result)


def classify(result: RolloutResult[WireEpisode], codec: RolloutCodec) -> adaptive.Outcome:
    if build_failed(result, codec):
        return adaptive.SKIP
    if removed_for_disk(result, codec):
        return adaptive.FILLER
    return outcome(result)


def saved_outcomes(store: RolloutStore) -> list[tuple[str, int, adaptive.Outcome]]:
    saved = []
    for result in store.iter_results():
        task, repeat = json.loads(result.request_id)
        saved.append((task, repeat, classify(result, store.codec)))
    return saved


async def screen_adaptive(
    spec: ScreenSpec,
    ev: Evaluator[str, WireEpisode],
    names: list[str],
    collection: Path,
    run_dir: Path,
) -> None:
    lock = asyncio.Lock()
    with open_store(collection, ev.manifest(), ev.codec) as store:
        scheduler = adaptive.Scheduler(names, cast(int, spec.target), peer_confirmed(spec.peer))
        scheduler.load(await asyncio.to_thread(saved_outcomes, store))
        logging.info("Adaptive screen resumed with %s", scheduler.counts())

        async def run_cell(name: str, repeat: int) -> adaptive.Outcome:
            task = (ScreeningTask(name, name),)
            request = plan_requests(task, repeats=repeat + 1, timeout_sec=ev.timeout_sec)[repeat]
            async with lock:
                await asyncio.to_thread(store.add_requests, [request])
            async with execute_cells([request], ev.run, concurrency=1) as results:
                async for result in results:
                    async with lock:
                        await asyncio.to_thread(store.save_result, result)
                    kind = classify(result, ev.codec)
                    if kind == adaptive.SKIP:
                        await asyncio.sleep(BUILD_RETRY_SEC)
                    return kind
            raise RuntimeError(f"no result for {request.id}")

        def progress(counts: dict[str, int]) -> None:
            write_json(run_dir / "progress.json", {"time": now(), **counts})

        counts = await adaptive.run(
            scheduler, run_cell, concurrency=spec.concurrency, progress=progress
        )
        verdicts = {s.name: s.verdict() for s in scheduler.states.values() if s.started}
        write_json(run_dir / "verdicts.json", cast(JsonValue, verdicts))
        logging.info("Adaptive screen finished with %s", counts)


async def execute(
    spec: ScreenSpec, config, work, task_data, collection: Path, run_dir: Path
) -> None:
    server = EnvServer(config, address="tcp://127.0.0.1:0", max_concurrent=spec.concurrency)
    server_task = asyncio.create_task(server.run())
    client = EnvClient(address=server.address)
    try:
        await client.wait_for_server_startup(timeout=30)
        ev = evaluator(spec, config, client, task_data)
        if spec.target is not None:
            await screen_adaptive(spec, ev, [w.id for w in work], collection, run_dir)
        else:
            await screen(
                collection=collection,
                tasks=work,
                evaluator=ev,
                repeats=spec.repeats,
                concurrency=spec.concurrency,
            )
    finally:
        await client.close()
        server_task.cancel()
        with suppress(asyncio.CancelledError):
            await server_task


@contextmanager
def serving(spec: EvalSpec, run_dir: Path):
    """eval_server.serving on this process's own GPUs (CUDA_VISIBLE_DEVICES)."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", spec.server.port))
    with (run_dir / "server.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "terminal_agents_rl.eval_server", str(run_dir)],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_ready(spec, process)
            yield
        finally:
            _stop_worker(run_dir, process)


def verify_workspace() -> str:
    if not WORKSPACE.is_dir():
        raise RuntimeError(f"workspace must be an existing directory: {WORKSPACE}")
    fstype = subprocess.check_output(
        ["findmnt", "-n", "-o", "FSTYPE", "-T", str(WORKSPACE)], text=True
    ).strip()
    if fstype in {"", "overlay", "rootfs", "tmpfs"}:
        raise RuntimeError(f"refusing {fstype or 'unknown'} storage at {WORKSPACE}")
    return fstype


def eval_spec(spec: ScreenSpec) -> EvalSpec:
    return EvalSpec(
        model=spec.model,
        revision=spec.revision,
        output=OUTPUT / "runs" / spec.name,
        seed=spec.seed,
        server=spec.server,
        agent=AgentSettings(
            max_steps=cast(int, spec.harness["max_steps"]),
            max_tokens=spec.sampling.max_tokens,
            context_length=cast(int, spec.harness["context_window_tokens"]),
            temperature=spec.sampling.temperature,
            top_p=spec.sampling.top_p,
        ),
    )


def _run(spec: ScreenSpec) -> Path:
    collection = OUTPUT / "collections" / spec.collection
    model_spec = eval_spec(spec)
    fstype = verify_workspace()
    run_dir = allocate_run(model_spec)
    logging.basicConfig(
        level=logging.INFO,
        handlers=[logging.FileHandler(run_dir / "run.log"), logging.StreamHandler()],
    )
    names = task_names(spec.tasks_file)
    config = environment(spec, names)
    task_data = load_task_data(config, names)
    work = [ScreeningTask(name, name) for name in names]
    record: dict[str, JsonValue] = {
        "status": "running",
        "started": now(),
        "host": socket.gethostname(),
        "devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "broker_url": os.environ.get("DSB_URL"),
        "spec": spec.model_dump(mode="json"),
        "collection": str(collection),
        "workspace_fstype": fstype,
    }
    write_json(run_dir / "run.json", record)
    write_json(run_dir / "spec.json", model_spec.model_dump(mode="json"))
    snapshot_source(run_dir)
    print(
        f"RUN_DIR={run_dir}\nCOLLECTION={collection}\nTASKS={len(work)}\n"
        f"REPEATS={spec.repeats}\nTARGET={spec.target}\nCONCURRENCY={spec.concurrency}",
        flush=True,
    )
    started = time.monotonic()
    try:
        with serving(model_spec, run_dir):
            asyncio.run(execute(spec, config, work, task_data, collection, run_dir))
        record["status"] = "complete"
    except BaseException as error:
        record["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        raise
    finally:
        record["finished"] = now()
        record["elapsed_sec"] = time.monotonic() - started
        write_json(run_dir / "run.json", record)
        if collection.exists():
            (run_dir / "summary.md").write_text(collection_view(collection).render() + "\n")
    return run_dir


def _interrupt(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def run(spec: ScreenSpec) -> Path:
    """Preflight the broker and run with SIGTERM-safe service cleanup."""
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        health = broker.health()
        logging.info("Broker preflight passed broker_id=%s", health.broker_id)
        return _run(spec)
    finally:
        _ = signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: run.py CONFIG.toml")
    run(ScreenSpec.read(Path(sys.argv[1])))
