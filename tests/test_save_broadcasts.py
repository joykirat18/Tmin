"""Keeping every Nth weight broadcast of a running job as a servable model."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import save_broadcasts  # noqa: E402


def broadcast(root: Path, step: int, finished: bool = True) -> Path:
    step_dir = root / f"step_{step}"
    step_dir.mkdir(parents=True)
    (step_dir / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    (step_dir / "model.safetensors.index.json").write_text("{}")
    if finished:
        (step_dir / ".finished").touch()
    return step_dir


def base_model(root: Path) -> Path:
    root.mkdir()
    (root / "config.json").write_text('{"tie_word_embeddings": true}')
    (root / "tokenizer.json").write_text("{}")
    (root / "model.safetensors-00001-of-00002.safetensors").write_bytes(b"base weights")
    return root


def describe_choosing_broadcasts():
    def it_takes_only_finished_broadcasts_at_a_multiple_of_every(tmp_path):
        broadcasts = tmp_path / "broadcasts"
        for step in (24, 25, 26, 50):
            broadcast(broadcasts, step)
        broadcast(broadcasts, 75, finished=False)
        due = save_broadcasts.due(broadcasts, tmp_path / "weights", every=25)
        assert [step for step, _ in due] == [25, 50]

    def it_never_saves_the_base_model_broadcast_at_step_0(tmp_path):
        broadcasts = tmp_path / "broadcasts"
        for step in (0, 25):
            broadcast(broadcasts, step)
        due = save_broadcasts.due(broadcasts, tmp_path / "weights", every=25)
        assert [step for step, _ in due] == [25]

    def it_skips_a_step_already_saved(tmp_path):
        broadcasts = tmp_path / "broadcasts"
        broadcast(broadcasts, 25)
        (tmp_path / "weights" / "step_25").mkdir(parents=True)
        assert save_broadcasts.due(broadcasts, tmp_path / "weights", every=25) == []


def describe_saving_a_broadcast():
    def it_builds_a_model_directory_from_the_weights_and_the_base_config(tmp_path):
        step_dir = broadcast(tmp_path / "broadcasts", 25)
        saved = save_broadcasts.save(step_dir, tmp_path / "weights", base_model(tmp_path / "base"))
        assert sorted(p.name for p in saved.iterdir()) == [
            "config.json",
            "model-00001-of-00001.safetensors",
            "model.safetensors.index.json",
            "tokenizer.json",
        ]
        assert (saved / "model-00001-of-00001.safetensors").read_bytes() == b"weights"

    def it_leaves_no_step_directory_behind_when_a_copy_is_cut_short(tmp_path, monkeypatch):
        step_dir = broadcast(tmp_path / "broadcasts", 25)
        real_copy = save_broadcasts.shutil.copyfile

        def fail_on_weights(source, dest):
            if "model-" in Path(source).name:
                raise FileNotFoundError(source)
            return real_copy(source, dest)

        monkeypatch.setattr(save_broadcasts.shutil, "copyfile", fail_on_weights)
        try:
            save_broadcasts.save(step_dir, tmp_path / "weights", base_model(tmp_path / "base"))
        except FileNotFoundError:
            pass
        assert not (tmp_path / "weights" / "step_25").exists()


def describe_the_command_line():
    def it_takes_config_and_tokenizer_from_the_model_it_is_given(tmp_path, monkeypatch):
        asked, watched = [], []
        monkeypatch.setattr(
            save_broadcasts, "base_model_dir", lambda m: asked.append(m) or tmp_path
        )
        monkeypatch.setattr(save_broadcasts, "watch", lambda *a: watched.append(a))
        monkeypatch.setattr(
            sys, "argv", ["save_broadcasts.py", str(tmp_path), "--model", "Qwen/Qwen3.5-9B"]
        )
        save_broadcasts.main()
        assert asked == ["Qwen/Qwen3.5-9B"]
        assert watched[0][3] == tmp_path


def describe_resolving_the_base_model():
    def it_looks_up_a_pinned_revision_given_as_name_at_revision(tmp_path, monkeypatch):
        calls = []

        def fake(name, revision=None, local_files_only=False):
            calls.append((name, revision, local_files_only))
            return str(tmp_path)

        monkeypatch.setattr("huggingface_hub.snapshot_download", fake)
        assert save_broadcasts.base_model_dir("Qwen/Qwen3.6-27B@abc123") == tmp_path
        assert calls == [("Qwen/Qwen3.6-27B", "abc123", True)]

    def it_falls_back_to_the_cached_default_when_the_pin_is_missing(tmp_path, monkeypatch):
        calls = []

        def fake(name, revision=None, local_files_only=False):
            calls.append(revision)
            if revision:
                raise FileNotFoundError(revision)
            return str(tmp_path)

        monkeypatch.setattr("huggingface_hub.snapshot_download", fake)
        assert save_broadcasts.base_model_dir("Qwen/Qwen3.6-27B@abc123") == tmp_path
        assert calls == ["abc123", None]
