"""Materialising Recursive Task Synthesis into the shared workspace."""

import io
import json
import tarfile

import pytest

from terminal_agents_rl import rst_corpus


def _archive(path, name="tasks/example/task.toml"):
    with tarfile.open(path, "w") as bundle:
        content = b'version = "1.0"\n'
        entry = tarfile.TarInfo(name)
        entry.size = len(content)
        bundle.addfile(entry, io.BytesIO(content))


def describe_preparing_the_corpus():
    def it_resumes_shards_with_receipts(tmp_path, monkeypatch):
        archive = tmp_path / "shard.tar"
        _archive(archive)
        shard = {
            "shard": "data/tasks-00000.tar",
            "task_count": 1,
            "sha256": rst_corpus._sha256(archive),
        }
        monkeypatch.setattr(rst_corpus, "_download", lambda destination, filename: archive)

        rst_corpus._prepare_shard(tmp_path / "out", shard)
        archive.unlink()
        rst_corpus._prepare_shard(tmp_path / "out", shard)

        assert (tmp_path / "out/tasks/example/task.toml").is_file()

    def it_rejects_a_shard_with_the_wrong_checksum(tmp_path, monkeypatch):
        archive = tmp_path / "shard.tar"
        _archive(archive)
        monkeypatch.setattr(rst_corpus, "_download", lambda destination, filename: archive)
        shard = {"shard": "data/tasks-00000.tar", "task_count": 1, "sha256": "wrong"}

        with pytest.raises(ValueError, match="checksum mismatch"):
            rst_corpus._prepare_shard(tmp_path / "out", shard)

    def it_recognises_only_a_completed_tree_without_materialising(tmp_path):
        destination = tmp_path / "corpus"
        (destination / "tasks").mkdir(parents=True)
        assert rst_corpus.prepared_tree(destination) is None
        (destination / "complete.json").write_text(json.dumps({"tasks": rst_corpus.EXPECTED_TASKS}))
        assert rst_corpus.prepared_tree(destination) == destination / "tasks"

    def it_adopts_an_already_extracted_complete_tree(tmp_path, monkeypatch):
        destination = tmp_path / "corpus"
        (destination / "tasks/example").mkdir(parents=True)
        (destination / "tasks/example/task.toml").write_text('version = "1.0"\n')
        monkeypatch.setattr(rst_corpus, "EXPECTED_TASKS", 1)

        report = rst_corpus.prepare(destination)

        assert report.tasks == 1
        assert (destination / "complete.json").is_file()
