import json
from pathlib import Path

from terminal_agents_rl.eval_rerun import pending, splice


def row(task: str, repetition: int, reward: float | None, ok: bool = True) -> dict:
    return {
        "task": task,
        "repetition": repetition,
        "ok": ok,
        "reward": reward,
        "trace_id": f"{task}-{repetition}-original",
    }


def finished_run(tmp_path: Path, rows: list[dict], recovered: list[dict] | None = None) -> Path:
    (tmp_path / "results.json").write_text(json.dumps(rows))
    if recovered is not None:
        (tmp_path / "recovered.json").write_text(json.dumps(recovered))
    return tmp_path


def describe_pending_trials():
    def it_lists_trials_that_failed_or_have_no_reward(tmp_path: Path) -> None:
        run = finished_run(
            tmp_path,
            [row("a", 0, 1.0), row("b", 0, None, ok=False), row("c", 1, 0.0, ok=False)],
        )
        assert pending(run) == [("b", 0), ("c", 1)]

    def it_skips_trials_whose_verdict_was_recovered(tmp_path: Path) -> None:
        run = finished_run(
            tmp_path,
            [row("a", 0, None, ok=False), row("b", 2, None, ok=False)],
            recovered=[{"task": "a", "repetition": 0, "reward": 0.0}],
        )
        assert pending(run) == [("b", 2)]

    def it_counts_a_clean_zero_as_a_verdict(tmp_path: Path) -> None:
        assert pending(finished_run(tmp_path, [row("a", 0, 0.0)])) == []


def describe_splicing_reruns():
    def it_replaces_only_the_rerun_trials_and_keeps_recovered_ones(tmp_path: Path) -> None:
        run = finished_run(
            tmp_path,
            [row("a", 0, 1.0), row("b", 0, None, ok=False), row("c", 1, None, ok=False)],
            recovered=[{"task": "c", "repetition": 1, "reward": 1.0}],
        )
        rerun = {**row("b", 0, 0.0), "trace_id": "b-0-rerun"}
        spliced = {(r["task"], r["repetition"]): r for r in splice(run, [rerun])}
        assert spliced[("a", 0)]["reward"] == 1.0
        assert spliced[("b", 0)]["trace_id"] == "b-0-rerun"
        assert spliced[("b", 0)]["rerun_of"] == "b-0-original"
        assert (spliced[("c", 1)]["ok"], spliced[("c", 1)]["reward"]) == (True, 1.0)

    def it_leaves_the_original_results_file_unchanged(tmp_path: Path) -> None:
        rows = [row("b", 0, None, ok=False)]
        run = finished_run(tmp_path, rows)
        splice(run, [row("b", 0, 1.0)])
        assert json.loads((run / "results.json").read_text()) == rows
