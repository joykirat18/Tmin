"""Keep every Nth weight broadcast of a running prime-rl job as a servable model.

    python scripts/save_broadcasts.py \\
        workspace/experiments/unhardened_verifier_stage1/runs/<run> --every 25 \\
        --model Qwen/Qwen3.5-4B

prime-rl writes the policy's full weights to ``output/<run>/broadcasts/step_N``
after each update so the samplers can load them, and deletes all but the last
two. Those files are the only copy of a step's weights short of an optimizer
checkpoint, which costs five times the disk. This watches the directory and
copies each finished broadcast whose step is a multiple of ``--every`` to
``<run>/weights/step_N``, beside the config and tokenizer of the base model the
run trained (``--model``), so the result is a model directory vLLM can serve
for an offline TB-Lite evaluation.

It only reads the run's files. Stop it with Ctrl-C; a copy in progress is left
as ``.step_N.partial`` and redone on the next start.
"""

from __future__ import annotations

import argparse
import re
import shutil
import time
from pathlib import Path

BROADCAST = re.compile(r"step_(\d+)")
BASE_MODEL = "Qwen/Qwen3.5-4B"


def base_model_dir(model: str = BASE_MODEL) -> Path:
    """The local Hugging Face snapshot of the base model."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, local_files_only=True))


def due(broadcasts: Path, weights: Path, every: int) -> list[tuple[int, Path]]:
    """Finished broadcasts at a multiple of *every* that are not saved yet, oldest first.

    Step 0 is the base model the run started from, which is already on disk, so it is never
    saved.
    """
    found = []
    for step_dir in broadcasts.glob("step_*"):
        match = BROADCAST.fullmatch(step_dir.name)
        if not match or int(match.group(1)) % every or int(match.group(1)) == 0:
            continue
        if (step_dir / ".finished").exists() and not (weights / step_dir.name).exists():
            found.append((int(match.group(1)), step_dir))
    return sorted(found)


def save(step_dir: Path, weights: Path, base: Path) -> Path:
    """Copy one broadcast and the base model's non-weight files into ``weights/step_N``."""
    final = weights / step_dir.name
    partial = weights / f".{step_dir.name}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    for source in base.iterdir():
        if "safetensors" not in source.name and source.is_file():
            shutil.copyfile(source, partial / source.name)
    for source in step_dir.iterdir():
        if not source.name.startswith("."):
            shutil.copyfile(source, partial / source.name)
    partial.rename(final)
    return final


def output_dir(run: Path, poll_sec: float, wait: bool = True) -> Path | None:
    """The run's single prime-rl output directory, waiting for the launcher to create it
    unless *wait* is false, in which case a run that never started gives None."""
    while not (run / "output").is_dir() or not any((run / "output").iterdir()):
        if not wait:
            return None
        time.sleep(poll_sec)
    (output,) = (run / "output").iterdir()
    return output


def save_due(broadcasts: Path, weights: Path, every: int, base: Path) -> None:
    for step, step_dir in due(broadcasts, weights, every):
        try:
            print(f"saved step {step} to {save(step_dir, weights, base)}", flush=True)
        except FileNotFoundError:
            # prime-rl rotated the broadcast out mid-copy; nothing left to save.
            shutil.rmtree(weights / f".{step_dir.name}.partial", ignore_errors=True)
            print(f"step {step} was deleted before it could be copied", flush=True)


def watch(run: Path, every: int, poll_sec: float, base: Path, once: bool = False) -> None:
    output = output_dir(run, poll_sec, wait=not once)
    if output is None:
        return
    broadcasts, weights = output / "broadcasts", run / "weights"
    print(f"watching {broadcasts}, saving every {every} steps to {weights}", flush=True)
    while True:
        save_due(broadcasts, weights, every, base)
        if once:
            return
        time.sleep(poll_sec)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="the run directory, runs/<run>")
    parser.add_argument("--every", type=int, default=25)
    parser.add_argument("--poll-sec", type=float, default=60.0)
    parser.add_argument("--once", action="store_true", help="save what is due, then exit")
    parser.add_argument("--model", default=BASE_MODEL, help="the base model the run trained")
    args = parser.parse_args()
    watch(args.run, args.every, args.poll_sec, base_model_dir(args.model), args.once)


if __name__ == "__main__":
    main()
