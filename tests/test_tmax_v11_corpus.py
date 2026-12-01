"""Turning TMax v1.1's published Harbor archive into a tree the training taskset loads."""

import tomllib
import zipfile

import pytest

from terminal_agents_rl import tmax_v11_corpus

CONFIG = """schema_version = "1.1"

[task]
name = "tmax/task_000001_aaaaaaaa-v1.1"
description = "sysadmin rotating logs"

[metadata]
task_id = "task_000001_aaaaaaaa"
scenario = "sysadmin rotating logs"

[agent]
timeout_sec = 600.0
user = "root"

[verifier]
timeout_sec = 300.0
user = "root"

[environment]
workdir = "/app"
"""


def _archive(path, config=CONFIG, task="task_000001_aaaaaaaa"):
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr(f"{task}/instruction.md", "Rotate the logs.")
        bundle.writestr(f"{task}/environment/Dockerfile", "FROM ubuntu:22.04\nUSER root\n")
        script = zipfile.ZipInfo(f"{task}/tests/test.sh")
        script.external_attr = 0o755 << 16
        bundle.writestr(script, "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n")
        bundle.writestr(f"{task}/task.toml", config)
    return path


def describe_extracting_the_archive():
    def it_drops_the_root_users_and_the_task_table_and_keeps_the_rest(tmp_path):
        tree = tmp_path / "tasks"
        tmax_v11_corpus.extract(_archive(tmp_path / "tasks.zip"), tree)
        config = tomllib.loads((tree / "task_000001_aaaaaaaa/task.toml").read_text())
        assert "task" not in config
        assert "user" not in config["agent"] and "user" not in config["verifier"]
        assert config["verifier"]["timeout_sec"] == 300.0
        assert config["metadata"]["scenario"] == "sysadmin rotating logs"

    def it_keeps_the_verifier_script_executable(tmp_path):
        tree = tmp_path / "tasks"
        tmax_v11_corpus.extract(_archive(tmp_path / "tasks.zip"), tree)
        assert (tree / "task_000001_aaaaaaaa/tests/test.sh").stat().st_mode & 0o100

    def it_refuses_a_task_that_runs_as_someone_other_than_root(tmp_path):
        archive = _archive(tmp_path / "tasks.zip", CONFIG.replace('user = "root"', 'user = "app"'))
        with pytest.raises(ValueError, match="not root"):
            tmax_v11_corpus.extract(archive, tmp_path / "tasks")

    def it_leaves_an_already_extracted_task_alone(tmp_path):
        tree = tmp_path / "tasks"
        tmax_v11_corpus.extract(_archive(tmp_path / "tasks.zip"), tree)
        (tree / "task_000001_aaaaaaaa/instruction.md").write_text("edited")
        tmax_v11_corpus.extract(_archive(tmp_path / "again.zip"), tree)
        assert (tree / "task_000001_aaaaaaaa/instruction.md").read_text() == "edited"

    def it_refuses_a_member_outside_its_task(tmp_path):
        with zipfile.ZipFile(tmp_path / "bad.zip", "w") as bundle:
            bundle.writestr("../escape.sh", "")
        with pytest.raises(ValueError, match="unexpected archive member"):
            tmax_v11_corpus.extract(tmp_path / "bad.zip", tmp_path / "tasks")


def describe_loading_an_extracted_task():
    def it_loads_through_the_training_taskset_named_by_its_directory(tmp_path):
        pytest.importorskip("verifiers", reason="verifiers is installed in prime-rl's environment")
        from terminal_agents_rl.verifiers_taskset import taskset_class

        tree = tmp_path / "tasks"
        tmax_v11_corpus.extract(_archive(tmp_path / "tasks.zip"), tree)
        cls = taskset_class()
        (task,) = cls(cls.Config(tasks_dir=str(tree))).load()
        assert task.data.name == "task_000001_aaaaaaaa"
        assert task.data.image.startswith("broker-context:")
