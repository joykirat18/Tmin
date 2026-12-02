"""Install the training tasks from the TMin-ZPD-Pools dataset into the workspace.

    uv run python scripts/prepare_tasks.py                 # build each environment from source
    uv run python scripts/prepare_tasks.py --images paper  # pull the prebuilt TMax images instead

Every task a paper training run draws from (all six configs of
`joykirat/TMin-ZPD-Pools`: 6,861 TMax-Hardened and 611 TMax-Unhardened tasks) ships in that
dataset as a standalone Harbor task folder. This puts each one where the training configs read
it:

    workspace/corpora/tmax-13k-v1.1/tarl-tasks/<task>     tmin_4b, tmin_27b, tmin_27b_judge,
                                                          one_pass_and_pool_size
    workspace/corpora/tmax-v1.1/loadable/tasks/<task>     hardened_verifier (suite tmax-v1.1)
    workspace/corpora/tmax15k/harbor-all/tasks/<task>     unhardened_* (suite tmax15k)

`--images` picks what each TMax-Hardened task's `environment/Dockerfile` does:

* `source` (default): build the environment from a public Ubuntu base and the task's own setup
  script, the recipe of the image the paper used. Needs only Docker Hub's `ubuntu` and the apt
  and PyPI mirrors. Package versions are those of the build date.
* `paper`: `FROM` the prebuilt `hamishi740/swerl-tmax-v3` or `hamishivi/swerl-tmax-hardened`
  image the paper's runs pulled (`environment/Dockerfile.paper`), while those images remain on
  Docker Hub.

TMax-Unhardened tasks always build from source, as they did in the paper's runs.
Re-running replaces the tasks it installs and leaves any other task in those folders alone.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

DATASET = "joykirat/TMin-ZPD-Pools"
REVISION = (
    "29237a7bdecd8e8ad3fc2e2e510045b8c7709ce1"  # TMin-ZPD-Pools commit with the task archives
)

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get("TARL_WORKSPACE", REPO / "workspace"))
CORPORA = WORKSPACE / "corpora"
TARL_TASKS = CORPORA / "tmax-13k-v1.1/tarl-tasks"
LOADABLE = CORPORA / "tmax-v1.1/loadable"
UNHARDENED = CORPORA / "tmax15k/harbor-all/tasks"


def download(name: str, revision: str, archives: Path | None) -> Path:
    if archives:
        return archives / name
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(DATASET, f"tasks/{name}", repo_type="dataset", revision=revision))


def unpack(archive: Path, scratch: Path) -> Path:
    with tarfile.open(archive) as tar:
        tar.extractall(scratch, filter="tar")  # keeps executable bits, refuses links out
    (tree,) = [p for p in scratch.iterdir() if p.is_dir()]
    return tree


def install(tree: Path, destination: Path, rewrite=None) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    for task in sorted(p for p in tree.iterdir() if (p / "task.toml").is_file()):
        out = destination / task.name
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(task, out)
        if rewrite:
            rewrite(out)
        count += 1
    return count


def use_paper_image(task: Path) -> None:
    environment = task / "environment"
    shutil.copy2(environment / "Dockerfile.paper", environment / "Dockerfile")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--images", choices=("source", "paper"), default="source")
    parser.add_argument("--revision", default=REVISION, help="dataset revision")
    parser.add_argument("--archives", type=Path, help="read the two archives from this folder")
    args = parser.parse_args()

    from terminal_agents_rl.tmax_v11_corpus import loadable_config

    def loadable(task: Path) -> None:
        if args.images == "paper":
            use_paper_image(task)
        toml = task / "task.toml"
        toml.write_text(loadable_config(toml.read_text(), task.name))

    with tempfile.TemporaryDirectory(dir=WORKSPACE if WORKSPACE.is_dir() else None) as scratch:
        scratch = Path(scratch)
        hardened = unpack(
            download("tmax-hardened.tar.gz", args.revision, args.archives), scratch / "h"
        )
        n = install(hardened, TARL_TASKS, use_paper_image if args.images == "paper" else None)
        print(f"{n} TMax-Hardened tasks -> {TARL_TASKS}")

        n = install(hardened, LOADABLE / "tasks", loadable)
        receipt = {"dataset": DATASET, "revision": args.revision, "tasks": n, "images": args.images}
        (LOADABLE / "complete.json").write_text(json.dumps(receipt, indent=1))
        print(f"{n} TMax-Hardened tasks -> {LOADABLE / 'tasks'} (suite tmax-v1.1)")

        unhardened = unpack(
            download("tmax-unhardened.tar.gz", args.revision, args.archives), scratch / "u"
        )
        n = install(unhardened, UNHARDENED)
        print(f"{n} TMax-Unhardened tasks -> {UNHARDENED} (suite tmax15k)")
    print(
        f"environments: {'prebuilt TMax images' if args.images == 'paper' else 'built from source'}"
    )


if __name__ == "__main__":
    main()
