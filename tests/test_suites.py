"""The bundled task suites and how they slice a Harbor task tree."""

from pathlib import Path

import pytest

from terminal_agents_rl import suites


def describe_the_bundled_development_ladder():
    def it_ships_a_task_tree_that_harbor_can_read():
        assert len(suites.get("dev").tasks) >= 8

    def it_gives_every_task_a_reference_solution_so_the_oracle_can_run():
        assert all(task.has_oracle for task in suites.get("dev").tasks)

    def it_spans_several_difficulties_so_reward_is_not_all_or_nothing():
        difficulties = {task.difficulty for task in suites.get("dev").tasks}
        assert difficulties == {"trivial", "easy", "medium"}


def describe_slicing_a_suite_by_difficulty():
    def it_selects_only_the_matching_tasks():
        assert {t.difficulty for t in suites.get("dev:easy").tasks} == {"easy"}

    def it_reports_positions_within_the_full_tree_because_that_is_what_harbor_indexes():
        full = [task.name for task in suites.get("dev").tasks]
        easy = suites.get("dev:easy")
        assert [full[i] for i in easy.indices] == [task.name for task in easy.tasks]

    def it_partitions_the_ladder_without_overlap_or_gaps():
        parts = ["dev:trivial", "dev:easy", "dev:medium"]
        covered = sorted(t.name for part in parts for t in suites.get(part).tasks)
        assert covered == sorted(t.name for t in suites.get("dev").tasks)


def describe_naming_a_suite():
    def it_accepts_a_path_to_any_task_tree():
        tree = suites.get("dev").root
        assert [t.name for t in suites.get(tree).tasks] == [t.name for t in suites.get("dev").tasks]

    def it_refuses_an_unknown_name_rather_than_silently_training_on_nothing():
        with pytest.raises(KeyError, match="Unknown task suite"):
            suites.get("no-such-suite")


def describe_listing_suites():
    def it_can_tell_whether_a_suite_is_ready_without_building_it():
        assert suites.get("dev").prepared

    def it_reports_an_unbuilt_suite_as_unprepared_rather_than_building_it(tmp_path):
        never = suites.TaskSuite(
            name="never",
            description="A tree that does not exist.",
            tree=lambda materialise=True: (
                (_ for _ in ()).throw(AssertionError("should not build")) if materialise else None
            ),
        )
        assert not never.prepared


def describe_recursive_task_synthesis_suites():
    def it_registers_the_full_corpus_and_difficulty_slices():
        assert {"rst", "rst:easy", "rst:medium", "rst:hard", "rst:unrated"} <= set(suites.names())


def describe_the_locally_runnable_terminalbench_slice():
    def it_keeps_a_listed_task_and_drops_one_the_broker_cannot_finish():
        keep = suites.get("terminalbench:safe-lite").keep
        runnable = suites.Task(name="chess-best-move", path=Path("chess-best-move"))
        too_slow = suites.Task(name="compile-compcert", path=Path("compile-compcert"))
        assert keep(runnable)
        assert not keep(too_slow)
