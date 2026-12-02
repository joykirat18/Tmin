"""Installing the released training tasks where the training configs read them."""

import json
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import prepare_tasks  # noqa: E402

HARDENED_TOML = """\
schema_version = "1.1"

[task]
name = "tmax/task_000001_aaaaaaaa-v1.1"
description = "a task"

[metadata]
task_id = "task_000001_aaaaaaaa"

[agent]
timeout_sec = 600.0

[verifier]
timeout_sec = 300.0
"""


def task(root: Path, name: str, toml: str, dockerfiles: dict[str, str]) -> None:
    folder = root / name
    (folder / "environment").mkdir(parents=True)
    (folder / "tests").mkdir()
    (folder / "task.toml").write_text(toml)
    (folder / "instruction.md").write_text("do it")
    verifier = folder / "tests" / "test.sh"
    verifier.write_text("#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n")
    verifier.chmod(0o755)
    for filename, text in dockerfiles.items():
        (folder / "environment" / filename).write_text(text)


@pytest.fixture
def archives(tmp_path):
    out = tmp_path / "archives"
    out.mkdir()
    trees = {
        "tmax-hardened": tmp_path / "src/tmax-hardened",
        "tmax-unhardened": tmp_path / "src/tmax-unhardened",
    }
    task(
        trees["tmax-hardened"],
        "task_000001_aaaaaaaa",
        HARDENED_TOML,
        {
            "Dockerfile": "FROM ubuntu:jammy-20260410\n",
            "Dockerfile.paper": "FROM hamishi740/swerl-tmax-v3:abc\n",
        },
    )
    task(
        trees["tmax-unhardened"],
        "task_000002_bbbbbbbb",
        'version = "1.0"\n',
        {"Dockerfile": "FROM ubuntu:22.04\n"},
    )
    for name, tree in trees.items():
        with tarfile.open(out / f"{name}.tar.gz", "w:gz") as tar:
            tar.add(tree, arcname=name)
    return out


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    corpora = tmp_path / "workspace/corpora"
    monkeypatch.setattr(prepare_tasks, "WORKSPACE", tmp_path / "workspace")
    monkeypatch.setattr(prepare_tasks, "TARL_TASKS", corpora / "tmax-13k-v1.1/tarl-tasks")
    monkeypatch.setattr(prepare_tasks, "LOADABLE", corpora / "tmax-v1.1/loadable")
    monkeypatch.setattr(prepare_tasks, "UNHARDENED", corpora / "tmax15k/harbor-all/tasks")
    return corpora


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["prepare_tasks.py", *args])
    prepare_tasks.main()


def describe_installing_tasks():
    def it_puts_each_corpus_where_its_configs_read_it(archives, workspace, monkeypatch):
        run(monkeypatch, "--archives", str(archives))
        hardened = workspace / "tmax-13k-v1.1/tarl-tasks/task_000001_aaaaaaaa"
        assert (hardened / "task.toml").read_text() == HARDENED_TOML
        assert (workspace / "tmax-v1.1/loadable/tasks/task_000001_aaaaaaaa").is_dir()
        assert (workspace / "tmax15k/harbor-all/tasks/task_000002_bbbbbbbb/task.toml").is_file()

    def it_keeps_the_verifier_executable(archives, workspace, monkeypatch):
        run(monkeypatch, "--archives", str(archives))
        verifier = workspace / "tmax-13k-v1.1/tarl-tasks/task_000001_aaaaaaaa/tests/test.sh"
        assert verifier.stat().st_mode & 0o111

    def it_rewrites_the_suite_copy_as_the_tmax_v11_suite_loads_it(archives, workspace, monkeypatch):
        run(monkeypatch, "--archives", str(archives))
        loadable = workspace / "tmax-v1.1/loadable"
        assert "[task]" not in (loadable / "tasks/task_000001_aaaaaaaa/task.toml").read_text()
        assert json.loads((loadable / "complete.json").read_text())["tasks"] == 1

    def it_builds_from_source_unless_asked_for_the_paper_images(archives, workspace, monkeypatch):
        dockerfile = (
            workspace / "tmax-13k-v1.1/tarl-tasks/task_000001_aaaaaaaa/environment/Dockerfile"
        )
        run(monkeypatch, "--archives", str(archives))
        assert dockerfile.read_text().startswith("FROM ubuntu:")
        run(monkeypatch, "--archives", str(archives), "--images", "paper")
        assert dockerfile.read_text() == "FROM hamishi740/swerl-tmax-v3:abc\n"
        loadable = (
            workspace / "tmax-v1.1/loadable/tasks/task_000001_aaaaaaaa/environment/Dockerfile"
        )
        assert loadable.read_text() == "FROM hamishi740/swerl-tmax-v3:abc\n"

    def it_leaves_other_tasks_in_the_tree_alone(archives, workspace, monkeypatch):
        other = workspace / "tmax-13k-v1.1/tarl-tasks/task_999999_cccccccc"
        other.mkdir(parents=True)
        run(monkeypatch, "--archives", str(archives))
        assert other.is_dir()
