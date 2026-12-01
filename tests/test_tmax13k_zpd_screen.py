"""The ZPD screen confirms tasks in one sequential pass and stops at its target."""

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments/zpd_screen_4b"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("zpd_adaptive", HERE / "adaptive.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


adaptive = load()


def state(*outcomes):
    task = adaptive.TaskState("t", 0)
    task.outcomes = dict(enumerate(outcomes))
    return task


def describe_a_task_verdict():
    def it_rejects_all_fail_or_all_pass_after_four() -> None:
        assert state(False, False, False, False).verdict() == "reject"
        assert state(True, True, True, True).verdict() == "reject"

    def it_waits_for_eight_when_one_to_three_of_four_pass() -> None:
        task = state(True, False, False, False)
        assert task.verdict() is None
        assert task.in_stage2
        assert task.wanted() == 4

    def it_confirms_two_to_six_of_eight() -> None:
        assert state(True, True, *[False] * 6).verdict() == "zpd"
        assert state(*[True] * 6, False, False).verdict() == "zpd"
        assert state(True, *[False] * 7).verdict() == "reject"
        assert state(*[True] * 7, False).verdict() == "reject"

    def it_keeps_a_task_while_the_band_is_still_in_reach() -> None:
        assert state(True, True, True, False, True, True, True).verdict() is None
        assert state(True, False, False, False, True, True, True, True).verdict() == "zpd"
        assert state(True, True, True, False, True, True, True, True).verdict() == "reject"

    def it_does_not_count_errors_and_replaces_them() -> None:
        task = state(True, None, False)
        assert task.verdict() is None
        assert task.wanted() == 2
        assert task.next_repeat() == 3

    def it_survives_one_burst_of_errors_across_a_tasks_rollouts() -> None:
        task = state(None, None, None, None)
        assert task.verdict() is None
        assert task.wanted() == 4

    def it_drops_a_task_with_more_than_six_errors() -> None:
        assert state(*[None] * 6, True).verdict() is None
        assert state(*[None] * 7).verdict() == "dropped"


def describe_a_cell_whose_image_never_built():
    def it_counts_as_neither_a_result_nor_an_error() -> None:
        scheduler = adaptive.Scheduler(["a"], target=5)
        scheduler.load([("a", r, adaptive.SKIP) for r in range(5)])
        task = scheduler.states["a"]
        assert task.verdict() is None
        assert task.errors == 0
        assert scheduler.next_cell() == ("a", 5)

    def it_lets_a_task_hit_by_a_registry_outage_recover() -> None:
        task = state(True, False, False)
        for repeat in range(3, 11):
            task.settle(repeat, adaptive.SKIP)
        assert task.verdict() is None
        assert task.wanted() == 1
        assert task.next_repeat() == 11


def describe_a_task_whose_sandbox_was_removed_for_disk_use():
    def it_is_dropped_at_once() -> None:
        task = state(True, False)
        task.settle(2, adaptive.FILLER)
        assert task.verdict() == "dropped"
        assert task.wanted() == 0

    def it_stays_dropped_after_a_restart() -> None:
        scheduler = adaptive.Scheduler(["a", "b"], target=10)
        scheduler.load([("a", 0, adaptive.FILLER)])
        assert scheduler.states["a"].verdict() == "dropped"
        assert scheduler.next_cell() == ("b", 0)


def describe_the_scheduler():
    def it_finishes_a_started_task_before_starting_another() -> None:
        scheduler = adaptive.Scheduler(["a", "b"], target=10)
        cells = [scheduler.next_cell() for _ in range(5)]
        assert cells == [("a", 0), ("a", 1), ("a", 2), ("a", 3), ("b", 0)]

    def it_puts_stage_two_cells_ahead_of_stage_one() -> None:
        scheduler = adaptive.Scheduler(["a", "b", "c"], target=10)
        scheduler.load([("b", r, False) for r in range(3)])
        scheduler.load([("c", r, r == 0) for r in range(4)])
        assert scheduler.next_cell() == ("c", 4)

    def it_stops_starting_tasks_once_confirmed_and_candidates_reach_target() -> None:
        scheduler = adaptive.Scheduler(["a", "b"], target=1)
        scheduler.load([("a", r, r == 0) for r in range(4)])
        cells = [scheduler.next_cell() for _ in range(5)]
        assert cells == [("a", 4), ("a", 5), ("a", 6), ("a", 7), None]

    def it_counts_tasks_confirmed_elsewhere_toward_a_shared_target() -> None:
        scheduler = adaptive.Scheduler(["a", "b"], target=10, elsewhere=lambda: 10)
        assert scheduler.next_cell() is None
        scheduler = adaptive.Scheduler(["a", "b"], target=10, elsewhere=lambda: 9)
        assert scheduler.next_cell() == ("a", 0)

    def it_resumes_from_saved_outcomes() -> None:
        scheduler = adaptive.Scheduler(["a"], target=5)
        scheduler.load([("a", 2, True)])
        assert scheduler.next_cell() == ("a", 0)
        assert scheduler.next_cell() == ("a", 1)
        assert scheduler.next_cell() == ("a", 3)


def describe_the_run_loop():
    def it_runs_until_the_target_is_confirmed_and_counts_each_verdict() -> None:
        # Task i passes on repeats below i: a0 0/8 reject, a1..a3 confirm at 1-3 of 4 then 8.
        names = [f"a{i}" for i in range(8)]
        scheduler = adaptive.Scheduler(names, target=2)
        ran = []

        async def run_cell(name: str, repeat: int):
            ran.append((name, repeat))
            await asyncio.sleep(0)
            return repeat < int(name[1:])

        counts = asyncio.run(adaptive.run(scheduler, run_cell, concurrency=3))
        assert counts["zpd"] >= 2
        assert counts["inflight"] == 0
        assert ("a7", 0) not in ran
        assert len(ran) == len(set(ran))
