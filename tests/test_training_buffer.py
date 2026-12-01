"""The probe's memory holder must never outlive its owning training attempt."""

import subprocess
import sys

import pytest

from terminal_agents_rl.training_buffer import reserve


def describe_training_buffer_lifetime():
    @pytest.mark.parametrize("training_fails", [False, True])
    def it_stops_the_holder_when_training_returns_or_raises(tmp_path, monkeypatch, training_fails):
        ready = tmp_path / "ready.json"
        real_popen = subprocess.Popen
        children = []

        def start_holder(command, **kwargs):
            assert command[-3:-1] == ["32", str(ready)]
            child = real_popen(
                [
                    sys.executable,
                    "-c",
                    'import pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text("{}"); time.sleep(600)',
                    str(ready),
                ],
                **kwargs,
            )
            children.append(child)
            return child

        monkeypatch.setattr(subprocess, "Popen", start_holder)
        try:
            with reserve(32, ready):
                assert children[0].poll() is None
                if training_fails:
                    raise ValueError("training failed")
        except ValueError:
            assert training_fails
        assert children[0].poll() is not None

    def it_refuses_to_train_if_the_holder_cannot_start(tmp_path, monkeypatch):
        real_popen = subprocess.Popen
        monkeypatch.setattr(
            subprocess,
            "Popen",
            lambda *a, **kw: real_popen([sys.executable, "-c", "raise SystemExit(3)"], **kw),
        )
        with pytest.raises(RuntimeError, match="TRAINING_BUFFER failed"):
            with reserve(32, tmp_path / "ready.json"):
                pytest.fail("Training started without the buffer")


def describe_the_training_supervisor():
    @pytest.mark.parametrize("exit_code", [0, 7])
    def it_keeps_the_holder_until_training_and_its_children_exit(tmp_path, monkeypatch, exit_code):
        import json
        import signal

        from terminal_agents_rl.training_buffer import run_command

        ready = tmp_path / "ready.json"
        child_pid = tmp_path / "child.pid"
        real_popen = subprocess.Popen
        holders = []

        def start(command, **kwargs):
            if "terminal_agents_rl.training_buffer" in command:
                assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-test"
                command = [
                    sys.executable,
                    "-c",
                    'import pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text("{}"); time.sleep(600)',
                    str(ready),
                ]
                holders.append(real_popen(command, **kwargs))
                return holders[-1]
            assert ready.exists()
            return real_popen(command, **kwargs)

        monkeypatch.setattr(subprocess, "Popen", start)
        prior_int = signal.getsignal(signal.SIGINT)
        code = run_command(
            [
                sys.executable,
                "-c",
                'import subprocess,sys,pathlib,time; p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(600)"]); pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(1); sys.exit(int(sys.argv[2]))',
                str(child_pid),
                str(exit_code),
            ],
            32,
            ready,
            "GPU-test",
        )
        assert code == exit_code
        assert holders[0].poll() is not None
        assert json.loads(ready.read_text())["status"] == "released"
        assert signal.getsignal(signal.SIGINT) == prior_int
        import psutil

        pid = int(child_pid.read_text())
        assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE

    @pytest.mark.parametrize("cause", ["cancel", "holder_failure"])
    def it_stops_training_on_cancellation_or_loss_of_the_holder(tmp_path, monkeypatch, cause):
        import os
        import signal
        import threading

        from terminal_agents_rl.training_buffer import run_command

        ready = tmp_path / "ready.json"
        real_popen = subprocess.Popen
        processes = []

        def start(command, **kwargs):
            if "terminal_agents_rl.training_buffer" in command:
                command = [
                    sys.executable,
                    "-c",
                    'import pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text("{}"); time.sleep(600)',
                    str(ready),
                ]
            process = real_popen(command, **kwargs)
            processes.append(process)
            return process

        def interrupt():
            if cause == "cancel":
                os.kill(os.getpid(), signal.SIGTERM)
            else:
                processes[0].terminate()

        monkeypatch.setattr(subprocess, "Popen", start)
        timer = threading.Timer(1, interrupt)
        timer.start()
        try:
            with pytest.raises(KeyboardInterrupt if cause == "cancel" else RuntimeError):
                run_command(
                    [sys.executable, "-c", "import time; time.sleep(600)"], 32, ready, "GPU-test"
                )
        finally:
            timer.cancel()
            timer.join()
        assert len(processes) == 2
        assert all(process.poll() is not None for process in processes)
