"""Check the TB-Lite and TB 2.1 task trees against the task files of the paper's evaluations.

    python experiments/eval_terminalbench/verify_tasks.py [tblite] [tb21]
    python experiments/eval_terminalbench/verify_tasks.py tb21 --tree DIR
    python experiments/eval_terminalbench/verify_tasks.py tblite --run RUN_DIR

`pinned/<bench>_task_hashes.json` is a verbatim copy of the `task_hashes.json` that run.py wrote into
the paper's runs (every paper run of a benchmark recorded the same one): for each evaluated task, as
the taskset names it, the sha256 of every file in its directory. This script hashes the same files the
same way (run.py's `tree_digest`) in the tree the configs name (TB-Lite: `[tblite] cache/<commit>`;
TB 2.1: `[tb21] tree`; both under TARL_WORKSPACE, default <repo>/workspace), or in `--tree DIR`, or
compares the `task_hashes.json` of a finished run (`--run RUN_DIR`). Added, missing and changed files
all count as differences. Exits 1 on any difference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("TARL_WORKSPACE", HERE.parents[1] / "workspace"))
BENCHES = ("tblite", "tb21")
# The prefix the taskset puts on task names (run.py's PREFIX).
PREFIX = {"tblite": "", "tb21": "terminal-bench/"}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree_digest(root: Path) -> dict[str, str]:
    """Every file under a task directory, as run.py records it."""
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}


def in_workspace(path: str) -> Path:
    return WORKSPACE / path.removeprefix("workspace/")


def default_tree(bench: str) -> Path:
    """The tree run.py reads, from the shared [tblite] / [tb21] section of the configs."""
    source = tomllib.loads((HERE / bench / "configs" / "tmin_4b.toml").read_text())[bench]
    if bench == "tblite":
        return in_workspace(source["cache"]) / source["commit"]
    return in_workspace(source["tree"])


def differences(expected: dict, actual: dict) -> list[str]:
    problems = []
    for name, files in expected.items():
        found = actual.get(name)
        if found is None:
            problems.append(f"{name}: task missing")
            continue
        for path in sorted(files.keys() | found.keys()):
            if path not in found:
                problems.append(f"{name}: {path} missing")
            elif path not in files:
                problems.append(f"{name}: {path} not in the pinned task")
            elif files[path] != found[path]:
                problems.append(f"{name}: {path} differs")
    problems += [f"{name}: task not in the pinned list" for name in actual.keys() - expected.keys()]
    return problems


def check(bench: str, tree: Path | None, run: Path | None) -> bool:
    expected = json.loads((HERE / "pinned" / f"{bench}_task_hashes.json").read_text())
    if run is not None:
        where = run / "task_hashes.json"
        actual = json.loads(where.read_text())
    else:
        where = tree or default_tree(bench)
        actual = {}
        for name in expected:
            directory = where / name.removeprefix(PREFIX[bench])
            actual[name] = tree_digest(directory) if directory.is_dir() else None
    problems = differences(expected, actual)
    files = sum(len(files) for files in expected.values())
    status = "OK" if not problems else f"{len(problems)} differences"
    print(f"{bench}: {len(expected)} tasks, {files} files pinned; {where}: {status}")
    for problem in problems[:50]:
        print(f"  {problem}")
    if len(problems) > 50:
        print(f"  ... and {len(problems) - 50} more")
    return not problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("benches", nargs="*", metavar="BENCH", help="tblite, tb21 (default both)")
    parser.add_argument("--tree", type=Path, help="task tree to check (one BENCH)")
    parser.add_argument("--run", type=Path, help="a run directory whose task_hashes.json to check")
    args = parser.parse_args()
    benches = args.benches or list(BENCHES)
    unknown = set(benches) - set(BENCHES)
    if unknown:
        parser.error(f"unknown BENCH {sorted(unknown)}; choose from {', '.join(BENCHES)}")
    if (args.tree or args.run) and len(benches) != 1:
        parser.error("--tree and --run take exactly one BENCH")
    ok = [check(bench, args.tree, args.run) for bench in benches]
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
