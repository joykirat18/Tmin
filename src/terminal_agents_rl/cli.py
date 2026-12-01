"""``terminal-agent`` -- train and inspect terminal agents.

The commands are ordered the way you use them: check the machine (``doctor``),
see what you can train on (``suites``, ``models``), prove the tasks and the
sandbox path work (``oracle``), then train (``train``).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Annotated

import cyclopts
from rich.console import Console
from rich.table import Table

from terminal_agents_rl import broker, models, oracle, suites, training

app = cyclopts.App(
    name="terminal-agent",
    help="Train terminal agents with RL in broker-provided sandboxes.",
)
console = Console()


@app.command(name="eval")
def evaluate(
    config: Path,
    *,
    dry_run: bool = False,
    prepare: bool = False,
    smoke: bool = False,
) -> int:
    """Evaluate from TOML, borrowing parked GPUs and preserving every trial.

    --dry-run prints the resolved plan without downloading or borrowing GPUs.
    --prepare downloads pinned tasks without starting a server.
    --smoke runs one repetition on the bundled trivial tasks.
    """
    import asyncio

    from terminal_agents_rl import evaluation
    from terminal_agents_rl.eval_config import EvalSpec

    spec = EvalSpec.read(config)
    if smoke:
        spec = spec.model_copy(
            update={
                "suite": "dev:trivial",
                "task_names": None,
                "tasks_file": None,
                "repetitions": 1,
                "output": spec.output.parent / "smoke" / spec.served_name.rsplit("/", 1)[-1],
            }
        )
    if dry_run:
        console.print_json(spec.model_dump_json())
        console.print(f"{len(evaluation.tasks_for(spec))} tasks per repetition")
    elif prepare:
        asyncio.run(evaluation.prepare(spec))
    else:
        console.print(f"Results: {evaluation.run(spec)}")
    return 0


@app.command(name="eval-report")
def evaluation_report(run_dir: Path) -> int:
    """Report completed trials and errors without starting or changing a run."""
    from terminal_agents_rl import evaluation
    from terminal_agents_rl.eval_config import EvalSpec

    spec = EvalSpec.model_validate_json((run_dir / "spec.json").read_text())
    names = [Path(t["path"]).name for t in evaluation.tasks_for(spec)]
    report = evaluation.summarize(run_dir, names, spec.repetitions)
    table = Table("repetition", "finished", "passed", "errors", "accuracy")
    for row in report["repetitions"]:
        accuracy = f"{row['accuracy']:.1%}" if row["complete"] else "incomplete"
        table.add_row(
            row["job"],
            f"{row['finished']}/{row['expected']}",
            str(row["passed"]),
            str(len(row["errors"])),
            accuracy,
        )
    console.print(table)
    if report["complete"]:
        console.print(f"Mean accuracy: {report['mean_accuracy']:.1%}")
    return 0 if report["complete"] else 1


@app.command
def doctor() -> int:
    """Check everything a training run needs before it needs it."""
    table = Table("check", "status", "detail", title="terminal-agents-rl preflight")
    ok = True
    for name, probe in (
        ("broker", _check_broker),
        ("harbor", _check_harbor),
        ("gpu", _check_gpu),
        ("suites", _check_suites),
    ):
        healthy, detail = probe()
        ok = ok and healthy
        table.add_row(name, "[green]ok[/]" if healthy else "[red]FAIL[/]", detail)
    console.print(table)
    return 0 if ok else 1


@app.command(name="suites")
def list_suites(
    name: Annotated[str | None, cyclopts.Parameter(help="Show the tasks in one suite.")] = None,
) -> None:
    """List the task suites available for training and evaluation."""
    if name is None:
        table = Table("suite", "tasks", "description")
        for suite_name in suites.names():
            suite = suites.SUITES[suite_name]
            count = _count_tasks(suite)
            table.add_row(suite_name, count, suite.description)
        console.print(table)
        return

    suite = suites.get(name)
    table = Table("task", "difficulty", "oracle", title=f"{suite.name} -- {suite.description}")
    for task in suite.tasks:
        table.add_row(task.name, task.difficulty or "-", "yes" if task.has_oracle else "no")
    console.print(table)


@app.command(name="models")
def list_models() -> None:
    """List the preselected policy models."""
    table = Table("alias", "source", "params (B)", "tuning", "rollouts", "vLLM share")
    for alias, model in models.CATALOG.items():
        where = (
            "shares the trainer's GPU"
            if model.serving is models.Serving.COLOCATED
            else "own GPU (serve it)"
        )
        table.add_row(
            alias,
            model.source,
            f"{model.params_b:g}",
            model.tuning,
            where,
            f"{model.vllm_memory_fraction:.0%}",
        )
    console.print(table)


@app.command(name="prepare")
def prepare_suite(
    suite: Annotated[str, cyclopts.Parameter(help="Suite name or path to a task tree.")],
) -> int:
    """Materialise a suite's task tree without training.

    A suite that has to be downloaded or translated does that work the first
    time something asks for its tasks. Doing it here instead keeps that cost off
    the clock of a training run, and out of the way of a GPU reservation.
    """
    resolved = suites.get(suite)
    with console.status(f"preparing {resolved.name}..."):
        tasks = resolved.tasks
    console.print(f"[green]{len(tasks)} task(s) ready[/] at {resolved.root}")
    return 0


@app.command(name="oracle")
def run_oracle(
    suite: Annotated[str, cyclopts.Parameter(help="Suite name or path to a task tree.")] = "dev",
    *,
    concurrency: Annotated[int, cyclopts.Parameter(help="Tasks to solve at once.")] = 4,
) -> int:
    """Solve every task with its own reference solution and check the verifier agrees.

    This is the smoke test for the whole sandbox path. If it fails, no amount of
    GPU time will produce a useful reward signal.
    """
    report = oracle.run(suites.get(suite), concurrency=concurrency)
    table = Table("task", "reward", title=f"oracle -- {report.suite}")
    for outcome in report.outcomes:
        reward = "-" if outcome.reward is None else f"{outcome.reward:g}"
        table.add_row(
            outcome.task, f"[green]{reward}[/]" if outcome.passed else f"[red]{reward}[/]"
        )
    console.print(table)
    console.print(f"trial output: {report.jobs_dir}")
    if report.healthy:
        console.print("[green]every task solved and verified[/]")
        return 0
    console.print(
        f"[red]{len(report.failures)} task(s) did not verify[/]; see the log in the trial directory"
    )
    return 1


@app.command(name="sandboxes")
def list_sandboxes(
    *,
    release: Annotated[
        bool,
        cyclopts.Parameter(help="Delete every sandbox listed. Only safe when nothing is training."),
    ] = False,
) -> int:
    """Show the sandboxes the broker is holding, and optionally reclaim them.

    A run that crashes leaves its containers behind until the broker's deadline
    sweep reaches them. This is how you find out, and how you get the memory back
    without waiting.
    """
    held = broker.sandboxes()
    if not held:
        console.print("[green]no sandboxes held[/]")
        return 0
    table = Table("sandbox", "image", "expires")
    for sandbox in held:
        table.add_row(
            str(sandbox.id),
            str(getattr(sandbox, "image", "-")),
            str(getattr(sandbox, "expires_at", "-")),
        )
    console.print(table)
    if release:
        console.print(f"[yellow]released {broker.release_sandboxes()} sandbox(es)[/]")
    return 0


@app.command(name="serve")
def serve(
    *,
    model: Annotated[
        str, cyclopts.Parameter(help="Catalog alias, hub repo id, or checkpoint path.")
    ],
    device: Annotated[
        str,
        cyclopts.Parameter(
            help="GPU index to serve from, or a comma-separated list to shard a large model across."
        ),
    ],
    port: Annotated[int, cyclopts.Parameter(help="Port to serve on; must match the run's.")] = 8100,
) -> int:
    """Run vLLM on its own GPU for a policy too large to share one with the trainer.

    Runs in the foreground on purpose. A server started and forgotten holds a
    whole GPU indefinitely, so it should die with the terminal that started it.
    """
    policy = models.resolve(model)
    # A 27B does not fit one card in bf16 even with nothing else on it, so the
    # server shards across however many devices it was given.
    shards = len([d for d in device.split(",") if d.strip()])
    console.print(
        f"serving [bold]{policy.source}[/] on gpu {device} ({shards} shard(s)), port {port}"
    )
    # `trl vllm-serve` is deprecated in favour of calling `vllm serve` directly,
    # but the flags it adds are load-bearing and easy to get wrong by hand: NCCL
    # weight transfer, so the trainer can push updated weights to the server,
    # and processed logprobs with no cap, which is where DPPO's behaviour policy
    # comes from. Keep using it until TRL removes it, then copy its flags.
    return subprocess.call(
        [
            "uv",
            "run",
            "trl",
            "vllm-serve",
            "--model",
            policy.source,
            "--port",
            str(port),
            "--tensor_parallel_size",
            str(shards),
            "--gpu-memory-utilization",
            str(policy.vllm_memory_fraction),
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": str(device)},
    )


@app.command
def train(
    *,
    model: Annotated[
        str, cyclopts.Parameter(help="Catalog alias, hub repo id, or checkpoint path.")
    ] = "qwen3.5-2b",
    suite: Annotated[str, cyclopts.Parameter(help="Task suite to train on.")] = "dev",
    algorithm: Annotated[
        training.Algorithm, cyclopts.Parameter(help="Policy-gradient objective.")
    ] = training.Algorithm.GRPO,
    steps: Annotated[int, cyclopts.Parameter(help="Optimizer steps.")] = 200,
    save_every: Annotated[int, cyclopts.Parameter(help="Steps between checkpoints.")] = 50,
    group_size: Annotated[int, cyclopts.Parameter(help="Rollouts per task; the GRPO group.")] = 8,
    tasks_per_step: Annotated[
        int, cyclopts.Parameter(help="Distinct tasks per optimizer step.")
    ] = 4,
    max_turns: Annotated[int, cyclopts.Parameter(help="Agent tool calls per episode.")] = 64,
    max_completion_tokens: Annotated[
        int | None,
        cyclopts.Parameter(
            help="Generated tokens per episode. Default: all the policy can handle."
        ),
    ] = None,
    epochs_per_batch: Annotated[
        int, cyclopts.Parameter(help="Optimizer passes over each generation batch.")
    ] = 1,
    divergence: Annotated[str, cyclopts.Parameter(help="DPPO trust region: 'tv' or 'kl'.")] = "tv",
    divergence_threshold: Annotated[
        float, cyclopts.Parameter(help="DPPO trust-region radius; smaller masks more tokens.")
    ] = 0.1,
    name: Annotated[str | None, cyclopts.Parameter(help="Run directory name.")] = None,
    dry_run: Annotated[
        bool, cyclopts.Parameter(help="Print the plan and exit without training.")
    ] = False,
) -> int:
    """Train a terminal agent with RL in broker-provided sandboxes."""
    spec = training.build(
        model=model,
        suite=suite,
        algorithm=algorithm,
        steps=steps,
        save_every=save_every,
        group_size=group_size,
        tasks_per_step=tasks_per_step,
        max_turns=max_turns,
        max_completion_tokens=max_completion_tokens,
        epochs_per_batch=epochs_per_batch,
        divergence=divergence,
        divergence_threshold=divergence_threshold,
        name=name,
    )
    table = Table("setting", "value", title="training run")
    for key, value in spec.summary().items():
        table.add_row(key, value)
    console.print(table)
    if dry_run:
        return 0
    console.print(f"[green]checkpoints written to[/] {training.train(spec)}")
    return 0


def _check_broker() -> tuple[bool, str]:
    try:
        health = broker.health()
    except broker.BrokerUnavailableError as exc:
        return False, str(exc)
    return health.status == "ok", f"{health.broker_id} (protocol {health.protocol_version})"


def _check_harbor() -> tuple[bool, str]:
    try:
        import harbor

        registered = broker.register()
    except Exception as exc:  # noqa: BLE001 -- a preflight reports, it does not raise
        return False, f"{type(exc).__name__}: {exc}"
    return True, f"harbor {getattr(harbor, '__version__', '?')}, environment type {registered!r}"


def _check_gpu() -> tuple[bool, str]:
    """Which cards this run can actually train on.

    Every question here is asked of the card itself rather than of the driver's
    inventory, because the two disagree. A failed card is still listed by
    `nvidia-smi` as present, idle and healthy -- it reports free memory and a
    name -- and only refuses when something opens a context on it. So it stays
    invisible to any preflight that merely counts devices, and surfaces later as
    whatever the next layer says: a server that will not start, an NCCL error, a
    tensor-parallel worker that "sees one device". One such card here
    masqueraded as all three in turn.
    """
    try:
        import torch
    except ImportError:
        return False, "torch is not installed"
    if not torch.cuda.is_available():
        return False, "no CUDA device visible"

    # Asked once and carried, because this is not a constant: on a box with a
    # card in this state `device_count()` has answered 8, 7 and 5 within a
    # minute, and a report that counts twice contradicts itself.
    visible = torch.cuda.device_count()
    usable, unusable, busy = [], [], []
    for index in range(visible):
        free = _free_gb(index)
        if free is None or not _card_works(index):
            unusable.append(index)
        elif free > 20:  # a shared box: only mostly-free cards are ours to take
            usable.append(index)
        else:
            busy.append(index)
    return bool(usable), _gpu_detail(visible, usable, unusable, busy)


def _gpu_detail(visible: int, usable: list, unusable: list, busy: list) -> str:
    """One line saying which cards are ours, whose fault the rest are, and what to do."""
    detail = f"{visible} visible, {len(usable)} free to train on: {usable}"
    if busy:
        detail += f"; in use: {busy}"
    if not unusable:
        return detail
    detail += f"; UNUSABLE (present but cannot allocate): {unusable}"
    # Only the cards that are both leaked *and* unusable. A leaked context on a
    # card that still allocates is harmless, and a reset on a shared box costs
    # whoever else is on that card -- so it is not offered for one that works.
    stuck = [index for index in _leaked_contexts() if index in set(unusable)]
    if stuck:
        cards = ",".join(str(index) for index in stuck)
        detail += (
            f"; {stuck} hold a leaked CUDA context -- no process owns them, and "
            "nothing inside this container can clear it. On the host: "
            f"`sudo nvidia-smi -i {cards} -r`"
        )
    return detail


def _leaked_contexts() -> list[int]:
    """Cards still holding a compute context whose process is gone.

    A worker killed with SIGKILL never runs its teardown, and the CUDA context
    it held outlives it. The card then reports itself idle -- `nvidia-smi` shows
    a couple of MiB used -- while refusing every allocation, which is precisely
    the shape that wasted hours here masquerading as a broken tensor-parallel
    setup. Nothing in the container can clear it; the context outlives the
    process and the PID namespace both, so only `nvidia-smi -r` from the host
    will.

    `nvidia-smi` still lists the orphaned context, with `[N/A]` where the pid
    should be. That is the one place the leak is visible, and so the only way to
    tell this apart from a card that is genuinely faulty -- which looks
    identical from inside and is not worth resetting a neighbour's GPU over.
    """
    apps = _nvidia_smi(["--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"])
    orphaned = {
        line.split(",")[0].strip()
        for line in apps or []
        if line.strip() and line.split(",")[-1].strip().strip("[]") in {"N/A", ""}
    }
    if not orphaned:
        return []
    inventory = _nvidia_smi(["--query-gpu=index,gpu_uuid", "--format=csv,noheader"])
    return sorted(
        int(line.split(",")[0])
        for line in inventory or []
        if line.strip() and line.split(",")[1].strip() in orphaned
    )


def _nvidia_smi(args: list[str]) -> list[str] | None:
    """Output lines of an `nvidia-smi` query, or None if it could not be asked."""
    import subprocess

    try:
        done = subprocess.run(  # noqa: S603 -- fixed argv, no shell
            ["nvidia-smi", *args], capture_output=True, text=True, timeout=15
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.splitlines() if done.returncode == 0 else None


def _free_gb(index: int) -> float | None:
    """Free memory on a card, or None if it cannot be asked."""
    import torch

    try:
        return torch.cuda.mem_get_info(index)[0] / 1e9
    except Exception:  # noqa: BLE001 -- a card that cannot be queried is unusable
        return None


def _card_works(index: int) -> bool:
    """Whether a card can actually hold a tensor.

    The one check that distinguishes a broken card from a broken program, and it
    costs a context and a few bytes.
    """
    import torch

    try:
        torch.zeros(8, device=f"cuda:{index}")
    except Exception:  # noqa: BLE001 -- any failure means the card is not usable
        return False
    return True


def _check_suites() -> tuple[bool, str]:
    try:
        tasks = suites.get("dev").tasks
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"
    missing = [task.name for task in tasks if not task.has_oracle]
    return not missing, f"{len(tasks)} bundled dev tasks" + (
        f"; no oracle for {missing}" if missing else ""
    )


def _count_tasks(suite: suites.TaskSuite) -> str:
    """Task count, or a note that the suite has to be prepared first.

    Listing must never download a dataset or translate a corpus, so an
    unprepared suite reports itself rather than quietly doing minutes of work.
    """
    if not suite.prepared:
        return "not prepared"
    try:
        return str(len(suite.tasks))
    except Exception:  # noqa: BLE001
        return "?"


def main() -> None:
    app()


if __name__ == "__main__":
    main()
